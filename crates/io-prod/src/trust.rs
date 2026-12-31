//! The day-1 cluster trust model, formalized (`docs/design/identity_persistence.md`
//! §5): ONE static cluster secret — a bundle of {cluster CA, node certificate, node
//! key} — distributed to every node; all inter-process QUIC is MUTUAL TLS against it.
//!
//! - Both directions verify: the server requires and validates the CLIENT certificate,
//!   the client validates the server certificate — against the same cluster CA.
//! - There is NO skip-verification path anywhere in this module, by construction
//!   (audit finding R7's enabler is unrepresentable).
//! - Per-node SPIFFE-style certificates from a real CA are deferred to an actual
//!   multi-tenant boundary; the SEAM (this type) stays the same when they land (P3+).

use std::sync::Arc;

use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::server::WebPkiClientVerifier;
use vd_core::NodeId;

/// ★ THE TAG TWO NODES MUST AGREE ON, INCLUDING THE UNIT THEY COUNT POSITIONS IN (slice S3;
/// owner-approved 2026-08-24, Q1 condition 2).
///
/// # Why the unit is in the tag rather than in a message
///
/// Between nodes there is no greeting to put a field in — the transport handshake is the whole
/// negotiation. Folding the unit into the tag makes a mismatched node refused **by the transport
/// itself**, with no new message and no new wire arm. That keeps the fleet half of this ruling out of
/// the ask-before-new-data rule entirely, and costs one string.
///
/// # What it CANNOT do, stated because both plans claimed otherwise
///
/// A tag mismatch produces a `no_application_protocol` alert: a connection error with **no field, no
/// value and no unit**. So this route buys the REFUSAL and cannot buy the DIAGNOSIS. That is why the
/// tag is built to be READ — the unit appears in it as text — and why every node states the same tag in
/// its start-up log and on its admin view. Gate on those, never on a message this route can never
/// carry.
///
/// ★ THE NUMBER AT ITS HEAD SAYS WHAT THE WORDS MEAN ([`vd_wire::version::MESH_MEANING`]; the physics track's F8-17b, ruling PH83). The
/// text is made in one place, and the admin view shows that very text.
#[must_use]
pub fn intershard_alpn(world_generation: u64) -> Vec<u8> {
    vd_wire::admin::coordinate_unit_tag(world_generation).into_bytes()
}

/// What the program that dials says about itself (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LinkRole {
    /// A computer of the cluster. It has an address, so whoever has something to say to it dials it.
    #[default]
    Node,
    /// A client. It has no address, so it is answered over its own connection, and that connection is its session.
    Client,
}

/// ★ THE TAG ON A DOOR (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (a)): [`intershard_alpn`] with two more
/// words, who dials and which node is dialed. A program answers to its own two tags and to no other, so the transport
/// itself refuses a wrong door, and the serving side knows the role before the first frame.
///
/// **Example.** The planet's computer ended, and the galaxy's computer started at the same address. A star system that
/// still has the old address dials it and asks for the planet. The galaxy's computer does not answer to that name, so
/// the frame for the planet never reaches the galaxy.
#[must_use]
pub fn door_alpn(world_generation: u64, dials: LinkRole, to: NodeId) -> Vec<u8> {
    let who = match dials {
        LinkRole::Node => "node",
        LinkRole::Client => "client",
    };
    let mut tag = intershard_alpn(world_generation);
    tag.extend_from_slice(format!("+{who}+to-{}", to.0).as_bytes());
    tag
}

/// Who dialed this connection, by the tag that both ends agreed on. `None` for a tag that is not of this door.
pub(crate) fn dialed_by(
    connection: &quinn::Connection,
    world_generation: u64,
    door: NodeId,
) -> Option<LinkRole> {
    let handshake = connection
        .handshake_data()?
        .downcast::<quinn::crypto::rustls::HandshakeData>()
        .ok()?;
    let tag = handshake.protocol?;
    [LinkRole::Node, LinkRole::Client]
        .into_iter()
        .find(|dials| door_alpn(world_generation, *dials, door) == tag)
}

/// What a program dials with: its identity, its role, and the tag for each door.
pub(crate) struct Dialer {
    tls: rustls::ClientConfig,
    world_generation: u64,
    role: LinkRole,
}

impl Dialer {
    /// The tag that this program offers at the door of `to`.
    pub(crate) fn tag(&self, to: NodeId) -> Vec<u8> {
        door_alpn(self.world_generation, self.role, to)
    }

    /// The configuration of one dial toward `to`.
    ///
    /// # Errors
    /// [`TrustError::Tls`] on TLS-config assembly failure.
    pub(crate) fn config(
        &self,
        to: NodeId,
        transport: Arc<quinn::TransportConfig>,
    ) -> Result<quinn::ClientConfig, TrustError> {
        let mut tls = self.tls.clone();
        tls.alpn_protocols = vec![self.tag(to)];
        let quic = quinn::crypto::rustls::QuicClientConfig::try_from(tls)
            .map_err(|e| TrustError::Tls(e.to_string()))?;
        let mut config = quinn::ClientConfig::new(Arc::new(quic));
        config.transport_config(transport);
        Ok(config)
    }
}

/// Trust setup failures (operator/config errors — loud and typed).
#[derive(Debug, thiserror::Error)]
pub enum TrustError {
    #[error("certificate generation: {0}")]
    Generate(String),
    #[error("tls config: {0}")]
    Tls(String),
}

/// The single cluster secret. Serialize the three DER blobs into the cluster's
/// secret store; every node loads the same bundle via [`ClusterTrust::from_der`].
#[derive(Clone)]
pub struct ClusterTrust {
    ca_cert_der: Vec<u8>,
    node_cert_der: Vec<u8>,
    node_key_pkcs8: Vec<u8>,
}

impl std::fmt::Debug for ClusterTrust {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The node key is SECRET: never let a debug log leak it.
        f.debug_struct("ClusterTrust")
            .field("ca_cert_der_len", &self.ca_cert_der.len())
            .field("node_cert_der_len", &self.node_cert_der.len())
            .field("node_key_pkcs8", &"<redacted>")
            .finish()
    }
}

impl ClusterTrust {
    /// Generate a fresh cluster bundle: a self-signed cluster CA and one node
    /// certificate (SANs: `cluster_name`, `localhost`) signed by it.
    ///
    /// # Errors
    /// [`TrustError::Generate`] on certificate-generation failure.
    pub fn generate(cluster_name: &str) -> Result<ClusterTrust, TrustError> {
        let gen_err = |e: rcgen::Error| TrustError::Generate(e.to_string());

        let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).map_err(gen_err)?;
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        ca_params.distinguished_name.push(
            rcgen::DnType::CommonName,
            format!("{cluster_name} cluster CA"),
        );
        let ca_key = rcgen::KeyPair::generate().map_err(gen_err)?;
        let ca_cert = ca_params.self_signed(&ca_key).map_err(gen_err)?;

        let mut node_params =
            rcgen::CertificateParams::new(vec![cluster_name.to_owned(), "localhost".to_owned()])
                .map_err(gen_err)?;
        node_params
            .distinguished_name
            .push(rcgen::DnType::CommonName, format!("{cluster_name} node"));
        node_params.extended_key_usages = vec![
            rcgen::ExtendedKeyUsagePurpose::ServerAuth,
            rcgen::ExtendedKeyUsagePurpose::ClientAuth,
        ];
        let node_key = rcgen::KeyPair::generate().map_err(gen_err)?;
        let node_cert = node_params
            .signed_by(&node_key, &ca_cert, &ca_key)
            .map_err(gen_err)?;

        Ok(ClusterTrust {
            ca_cert_der: ca_cert.der().to_vec(),
            node_cert_der: node_cert.der().to_vec(),
            node_key_pkcs8: node_key.serialize_der(),
        })
    }

    /// Load the bundle from its three DER blobs (the deployed cluster secret).
    #[must_use]
    pub fn from_der(
        ca_cert_der: Vec<u8>,
        node_cert_der: Vec<u8>,
        node_key_pkcs8: Vec<u8>,
    ) -> ClusterTrust {
        ClusterTrust {
            ca_cert_der,
            node_cert_der,
            node_key_pkcs8,
        }
    }

    /// The three DER blobs, for writing into the cluster's secret store.
    /// Order: (ca_cert, node_cert, node_key_pkcs8) — the key is SECRET.
    #[must_use]
    pub fn to_der_parts(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        (
            self.ca_cert_der.clone(),
            self.node_cert_der.clone(),
            self.node_key_pkcs8.clone(),
        )
    }

    /// Write the bundle into a directory as three DER files (`ca.der`,
    /// `node.der`, `key.der`) — the dev/test cluster-secret distribution.
    ///
    /// # Errors
    /// Filesystem failures.
    pub fn write_der_dir(&self, dir: &std::path::Path) -> Result<(), std::io::Error> {
        std::fs::create_dir_all(dir)?;
        // The directory holds the node's PRIVATE key — lock it to the owner before
        // any secret lands (no world-readable window). The certs are public; the
        // key is written 0600.
        restrict_dir(dir)?;
        std::fs::write(dir.join("ca.der"), &self.ca_cert_der)?;
        std::fs::write(dir.join("node.der"), &self.node_cert_der)?;
        let key_path = dir.join("key.der");
        write_secret(&key_path, &self.node_key_pkcs8)?;
        Ok(())
    }

    /// Load a bundle written by [`ClusterTrust::write_der_dir`].
    ///
    /// # Errors
    /// Filesystem failures (missing/unreadable files).
    pub fn from_der_dir(dir: &std::path::Path) -> Result<ClusterTrust, std::io::Error> {
        Ok(ClusterTrust {
            ca_cert_der: std::fs::read(dir.join("ca.der"))?,
            node_cert_der: std::fs::read(dir.join("node.der"))?,
            node_key_pkcs8: std::fs::read(dir.join("key.der"))?,
        })
    }

    fn roots(&self) -> Result<rustls::RootCertStore, TrustError> {
        let mut roots = rustls::RootCertStore::empty();
        roots
            .add(CertificateDer::from(self.ca_cert_der.clone()))
            .map_err(|e| TrustError::Tls(e.to_string()))?;
        Ok(roots)
    }

    fn chain(&self) -> Vec<CertificateDer<'static>> {
        vec![
            CertificateDer::from(self.node_cert_der.clone()),
            CertificateDer::from(self.ca_cert_der.clone()),
        ]
    }

    fn key(&self) -> PrivateKeyDer<'static> {
        PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(self.node_key_pkcs8.clone()))
    }

    /// quinn server config: presents the node certificate AND requires a client
    /// certificate chained to the cluster CA (mutual TLS).
    ///
    /// # Errors
    /// [`TrustError::Tls`] on TLS-config assembly failure.
    pub fn quinn_server_config(
        &self,
        world_generation: u64,
    ) -> Result<quinn::ServerConfig, TrustError> {
        self.server_config(vec![intershard_alpn(world_generation)])
    }

    /// The door of one node of the mesh: it answers to its own name, from a computer and from a client ([`door_alpn`]).
    ///
    /// # Errors
    /// [`TrustError::Tls`] on TLS-config assembly failure.
    pub(crate) fn door_config(
        &self,
        world_generation: u64,
        door: NodeId,
    ) -> Result<quinn::ServerConfig, TrustError> {
        self.server_config(vec![
            door_alpn(world_generation, LinkRole::Node, door),
            door_alpn(world_generation, LinkRole::Client, door),
        ])
    }

    /// A server that presents the node certificate, requires a client certificate of this cluster and answers to
    /// `tags`.
    fn server_config(&self, tags: Vec<Vec<u8>>) -> Result<quinn::ServerConfig, TrustError> {
        let tls_err = |e: rustls::Error| TrustError::Tls(e.to_string());
        let verifier = WebPkiClientVerifier::builder(Arc::new(self.roots()?))
            .build()
            .map_err(|e| TrustError::Tls(e.to_string()))?;
        let mut tls = rustls::ServerConfig::builder()
            .with_client_cert_verifier(verifier)
            .with_single_cert(self.chain(), self.key())
            .map_err(tls_err)?;
        tls.alpn_protocols = tags;
        let quic = quinn::crypto::rustls::QuicServerConfig::try_from(tls)
            .map_err(|e| TrustError::Tls(e.to_string()))?;
        Ok(quinn::ServerConfig::with_crypto(Arc::new(quic)))
    }

    /// quinn client config: verifies the server against the cluster CA AND presents
    /// the node certificate as the client identity (mutual TLS).
    ///
    /// # Errors
    /// [`TrustError::Tls`] on TLS-config assembly failure.
    pub fn quinn_client_config(
        &self,
        world_generation: u64,
    ) -> Result<quinn::ClientConfig, TrustError> {
        let mut tls = self.client_tls()?;
        tls.alpn_protocols = vec![intershard_alpn(world_generation)];
        let quic = quinn::crypto::rustls::QuicClientConfig::try_from(tls)
            .map_err(|e| TrustError::Tls(e.to_string()))?;
        Ok(quinn::ClientConfig::new(Arc::new(quic)))
    }

    /// What a node of the mesh dials with.
    ///
    /// # Errors
    /// [`TrustError::Tls`] on TLS-config assembly failure.
    pub(crate) fn dialer(
        &self,
        world_generation: u64,
        role: LinkRole,
    ) -> Result<Dialer, TrustError> {
        Ok(Dialer {
            tls: self.client_tls()?,
            world_generation,
            role,
        })
    }

    /// The side that dials: it verifies the server against the cluster CA and presents the node certificate.
    fn client_tls(&self) -> Result<rustls::ClientConfig, TrustError> {
        rustls::ClientConfig::builder()
            .with_root_certificates(self.roots()?)
            .with_client_auth_cert(self.chain(), self.key())
            .map_err(|e| TrustError::Tls(e.to_string()))
    }
}

/// Lock a secret-bearing directory to its owner (0700) on Unix; a no-op elsewhere.
#[cfg(unix)]
fn restrict_dir(dir: &std::path::Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
}
#[cfg(not(unix))]
fn restrict_dir(_dir: &std::path::Path) -> std::io::Result<()> {
    Ok(())
}

/// Write a secret file created 0600 on Unix (owner-only) so the private key never
/// has a world-readable window; a plain write elsewhere.
#[cfg(unix)]
fn write_secret(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(bytes)
}
#[cfg(not(unix))]
fn write_secret(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    std::fs::write(path, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("tokio runtime")
    }

    /// Attempt a full QUIC handshake: a server under `server_trust` and a client
    /// under `client_trust`. Returns whether BOTH sides completed.
    fn handshake(server_trust: &ClusterTrust, client_trust: &ClusterTrust) -> bool {
        let rt = runtime();
        let server_config = server_trust.quinn_server_config(0).expect("server config");
        let client_config = client_trust.quinn_client_config(0).expect("client config");
        rt.block_on(async move {
            let bind: SocketAddr = "127.0.0.1:0".parse().expect("addr");
            let server = quinn::Endpoint::server(server_config, bind).expect("server endpoint");
            let server_addr = server.local_addr().expect("addr");
            let accept = tokio::spawn(async move {
                let incoming = server.accept().await?;
                incoming.await.ok()
            });

            let mut client = quinn::Endpoint::client(bind).expect("client endpoint");
            client.set_default_client_config(client_config);
            let client_side = match client.connect(server_addr, "localhost") {
                Ok(connecting) => connecting.await.ok(),
                Err(_) => None,
            };
            let server_side = accept.await.ok().flatten();
            match (client_side, server_side) {
                (Some(_), Some(server_conn)) => {
                    // MUTUAL: the server saw and validated a client certificate.
                    let identity = server_conn.peer_identity();
                    identity.is_some()
                }
                _ => false,
            }
        })
    }

    #[test]
    fn mtls_handshake_succeeds_with_the_shared_bundle() {
        let trust = ClusterTrust::generate("vd-test-cluster").expect("generate");
        assert!(
            handshake(&trust, &trust),
            "shared cluster trust must handshake mutually"
        );
    }

    #[test]
    fn a_foreign_cluster_is_rejected_in_both_directions() {
        let ours = ClusterTrust::generate("vd-test-cluster").expect("generate");
        let theirs = ClusterTrust::generate("vd-evil-cluster").expect("generate");
        assert!(
            !handshake(&ours, &theirs),
            "a client from another cluster must be rejected"
        );
        assert!(
            !handshake(&theirs, &ours),
            "a server from another cluster must be rejected"
        );
    }

    const WORLD: u64 = 7;

    /// One dial of `role` that asks for the node `asked` at the door of the node `stands`: who the door heard, or none.
    fn dial_a_door(stands: NodeId, asked: NodeId, role: LinkRole) -> Option<LinkRole> {
        let trust = ClusterTrust::generate("vd-test-cluster").expect("generate");
        let door = trust.door_config(WORLD, stands).expect("the door");
        let dialer = trust.dialer(WORLD, role).expect("the dialer");
        let config = dialer.config(asked, Arc::default()).expect("the dial");
        dial_with(door, config, stands)
    }

    /// One dial at a door: who the door heard, or none where either side refused.
    fn dial_with(
        door: quinn::ServerConfig,
        config: quinn::ClientConfig,
        stands: NodeId,
    ) -> Option<LinkRole> {
        let rt = runtime();
        rt.block_on(async move {
            let bind: SocketAddr = "127.0.0.1:0".parse().expect("addr");
            let door = quinn::Endpoint::server(door, bind).expect("server endpoint");
            let addr = door.local_addr().expect("addr");
            let heard = tokio::spawn(async move {
                let connection = door.accept().await?.await.ok()?;
                dialed_by(&connection, WORLD, stands)
            });
            let caller = quinn::Endpoint::client(bind).expect("client endpoint");
            let dial = caller.connect_with(config, addr, "localhost");
            let dialed = dial.expect("a dial").await;
            let heard = heard.await.expect("the door's task");
            dialed.ok().and(heard)
        })
    }

    #[test]
    fn a_door_answers_to_its_own_name_alone_and_knows_who_dials() {
        let (planet, galaxy) = (NodeId(42), NodeId(43));
        let dialed = [LinkRole::Node, LinkRole::Client].map(|role| {
            (
                dial_a_door(planet, planet, role),
                dial_a_door(galaxy, planet, role),
            )
        });
        assert_eq!(
            dialed,
            [(Some(LinkRole::Node), None), (Some(LinkRole::Client), None)]
        );
    }

    /// ★ G-MEANING (the physics track's F8-17b, rule (n); ruling PH83; the step 1 plan's §3.128): two programs
    /// whose words mean something else get no connection, whichever of the two dials, a computer and a client
    /// alike. The older one offers this build's own tag with the number before ([`vd_wire::version::MESH_MEANING`]).
    /// (The first of the three is the guard: with one number the same two hands do meet.)
    ///
    /// **Example.** One star system's computer was not started again with the others, and it dials the new
    /// gateway. The door refuses it. So no gateway waits for words on a window on which the older computer
    /// never says them.
    #[test]
    fn two_programs_whose_words_mean_something_else_do_not_meet() {
        let planet = NodeId(42);
        let trust = ClusterTrust::generate("vd-test-cluster").expect("generate");
        let tag = |role: LinkRole, number: u16| {
            let tag = String::from_utf8(door_alpn(WORLD, role, planet)).expect("text");
            let (head, rest) = tag.split_once('+').expect("a number, then the rest");
            assert_eq!(
                head,
                format!("vd-intershard/{}", vd_wire::version::MESH_MEANING)
            );
            format!("vd-intershard/{number}+{rest}").into_bytes()
        };
        let meets = |role: LinkRole, stands: u16, dials: u16| {
            let door = [LinkRole::Node, LinkRole::Client].map(|role| tag(role, stands));
            let door = trust.server_config(door.into()).expect("the door");
            let mut tls = trust.client_tls().expect("the dialer");
            tls.alpn_protocols = vec![tag(role, dials)];
            let quic = quinn::crypto::rustls::QuicClientConfig::try_from(tls).expect("tls");
            let config = quinn::ClientConfig::new(Arc::new(quic));
            dial_with(door, config, planet).is_some()
        };
        let (new, old) = (
            vd_wire::version::MESH_MEANING,
            vd_wire::version::MESH_MEANING - 1,
        );
        for role in [LinkRole::Node, LinkRole::Client] {
            let met = [(new, new), (new, old), (old, new)].map(|(a, b)| meets(role, a, b));
            assert_eq!(met, [true, false, false], "{role:?}");
        }
    }

    #[test]
    fn der_roundtrip_preserves_the_working_bundle() {
        let trust = ClusterTrust::generate("vd-test-cluster").expect("generate");
        let (ca, cert, key) = trust.to_der_parts();
        let reloaded = ClusterTrust::from_der(ca, cert, key);
        assert!(
            handshake(&trust, &reloaded),
            "a reloaded bundle is the same trust"
        );
    }

    #[test]
    fn der_dir_roundtrip_preserves_the_bundle() {
        let trust = ClusterTrust::generate("vd-test-cluster").expect("generate");
        let dir = std::env::temp_dir().join(format!("vd-trust-{}", std::process::id()));
        trust.write_der_dir(&dir).expect("write");
        let reloaded = ClusterTrust::from_der_dir(&dir).expect("read");
        assert!(
            handshake(&trust, &reloaded),
            "same trust after the round trip"
        );
        std::fs::remove_dir_all(&dir).expect("cleanup");
        assert!(
            ClusterTrust::from_der_dir(&dir).is_err(),
            "missing dir is loud"
        );
    }

    #[cfg(unix)]
    #[test]
    fn der_dir_locks_the_private_key_to_the_owner() {
        use std::os::unix::fs::PermissionsExt;
        let trust = ClusterTrust::generate("vd-test-cluster").expect("generate");
        let dir = std::env::temp_dir().join(format!("vd-trust-perm-{}", std::process::id()));
        trust.write_der_dir(&dir).expect("write");
        let dir_mode = std::fs::metadata(&dir)
            .expect("dir meta")
            .permissions()
            .mode()
            & 0o777;
        let key_mode = std::fs::metadata(dir.join("key.der"))
            .expect("key meta")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, 0o700, "trust dir is owner-only");
        assert_eq!(key_mode, 0o600, "private key is owner-read/write only");
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn debug_never_prints_the_key() {
        let trust = ClusterTrust::generate("vd-test-cluster").expect("generate");
        let rendered = format!("{trust:?}");
        assert!(rendered.contains("<redacted>"));
        // No raw key byte rendering sneaks in.
        assert!(!rendered.contains("node_key_pkcs8: ["));
    }
}

#[cfg(test)]
mod alpn_carries_the_unit {
    //! The fleet half of slice S3, proven where the tag is actually built.
    use super::*;

    #[test]
    fn the_tag_the_transport_offers_carries_this_builds_unit_and_world_and_can_be_read() {
        // An arbitrary world generation, so the two halves cannot be confused for each other: if the tag
        // ever printed the unit twice, this value would be missing and the assertion below would fail.
        const WORLD: u64 = 0x0123_4567_89ab_cdef;
        let tag = String::from_utf8(intershard_alpn(WORLD)).expect("the tag is text on purpose");
        let head = format!("vd-intershard/{}+", vd_wire::version::MESH_MEANING);
        assert!(tag.starts_with(&head), "the number of the meaning: {tag}");
        // READABLE, because a tag mismatch is refused by the transport with no field, no value and no
        // unit. An operator comparing two nodes has this string and nothing else.
        assert!(
            tag.contains(&format!(
                "{:016x}",
                vd_core::store_stamp::coordinate_generation()
            )),
            "the unit must be readable in the tag: {tag}"
        );
        // ★ AND THE WORLD'S OWN SHAPE, which the unit alone does not cover: two builds can count in the
        // same millimetres and still disagree about how big the galaxy is.
        assert!(
            tag.contains(&format!("{WORLD:016x}")),
            "the world generation must be readable in the tag: {tag}"
        );
        // And it is EXACTLY what the admin view states, so comparing two nodes' views compares what the
        // handshake compared — not a second rendering that could differ.
        assert_eq!(tag, vd_wire::admin::coordinate_unit_tag(WORLD));
    }

    #[test]
    fn both_ends_of_a_connection_offer_the_same_tag_and_a_different_world_is_a_different_tag() {
        // NON-VACUITY: a tag built differently on the two sides would refuse every connection, which is
        // the failure this whole mechanism would be blamed for.
        assert_eq!(intershard_alpn(7), intershard_alpn(7));
        // ★ AND THE ARM THAT MAKES IT A CHECK RATHER THAN A DECORATION: two builds that serve DIFFERENT
        // worlds must offer different tags, or the transport has nothing to refuse on. Without this the
        // test above passes for a tag that ignores its argument entirely.
        assert_ne!(intershard_alpn(7), intershard_alpn(8));
    }

    #[test]
    fn the_tag_of_a_door_can_be_read_and_names_the_dialer_and_the_door() {
        let tags = [LinkRole::Node, LinkRole::Client]
            .map(|dials| String::from_utf8(door_alpn(7, dials, NodeId(42))).expect("text"));
        let base = vd_wire::admin::coordinate_unit_tag(7);
        assert_eq!(
            tags,
            [format!("{base}+node+to-42"), format!("{base}+client+to-42")]
        );
    }
}
