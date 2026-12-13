//! ★ THE FINE WORDS A REALM STORE HOLDS (a bench reading, the cluster down): each form's input words, so a reader can tell
//! whether its own word is among them; with the stored artifact's two words for this build beside them.
//!
//! `VD_REALM_STORE=<store> cargo run --release -p vd-bins --example fine_words`

use vd_sim::stub::built_store::{FineForm, fine_words};

fn main() {
    let body = vd_bins::home_body(vd_bins::DEV.universe_seed).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let store = vd_bins::open_realm_store(
        &vd_bins::process_env(),
        vd_core::pose::RealmId::Planet(body.seed()),
    )
    .expect("the store opens")
    .expect("VD_REALM_STORE names a file");
    for form in [
        FineForm::Raw,
        FineForm::Finished,
        FineForm::Far,
        FineForm::Plants,
    ] {
        let words = fine_words(&store, form).expect("the words read");
        println!(
            "{form:?}: {}",
            words
                .iter()
                .map(|w| format!("{w:#x}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    if let Ok(Some(a)) = vd_bins::artifact_store::read_artifact(
        &store,
        vd_terrain::artifact_world_tag(vd_bins::DEV.universe_seed),
        &lattice,
    ) {
        use vd_terrain::fine::level::FineLevel;
        use vd_terrain::fine::tile::input_word_of;
        // The tiles named on the command line (`level,face,tx,ty`): whether each is held finished.
        for t in std::env::args().skip(1) {
            let v: Vec<u32> = t.split(',').map(|x| x.parse().expect("a number")).collect();
            let level = if v[0] == 1 {
                FineLevel::L1
            } else {
                FineLevel::L2
            };
            let at = vd_sim::stub::built_store::FineAt {
                form: FineForm::Finished,
                input: input_word_of(level, a.digest()),
                level: level.id(),
                face: v[1] as u8,
                tx: v[2],
                ty: v[3],
            };
            let held = vd_sim::stub::built_store::read_fine_record(&store, &at);
            println!("{t}: {:?}", held.map(|r| r.map(|b| b.len())));
        }
        println!(
            "this build's words for the stored world: L1 {:#x}, L2 {:#x}",
            input_word_of(FineLevel::L1, a.digest()),
            input_word_of(FineLevel::L2, a.digest())
        );
    }
}
