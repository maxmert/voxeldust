//! ★ A BLOCK OF BYTES GOES AS A BLOCK (F8-17a, ruling PH83; the step 1 plan's §3.127).
//!
//! A field `bytes: Vec<u8>` is a list of numbers to the codec, and it wrote and read each byte by itself. RUN (release): a part of a
//! tile of the ground, 32 KB, took 17 µs to write and 17 µs to read, and one copy takes 0.5 µs; a snapshot of 1 200 bytes took 2.1 and
//! 0.7 µs, and one copy takes 0.1. ★ THE BYTES ARE THE SAME EITHER WAY (the length, then the bytes), on the wire and in a stored row: so
//! nothing changes for a peer of an older build or for a store.
//!
//! On a field: `#[serde(with = "vd_core::as_bytes")]`. As a value of its own: [`Block`].
//!
//! **Example.** A pilot flies over the home belt at 1 km/s, and 28 parts of ground a second go to the pilot. Each one was written and read
//! byte by byte at five places: in the planet's store, twice for the way to the gateway, and there again.

use serde::de::value::SeqAccessDeserializer;
use serde::de::{Error, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Write a block.
///
/// # Errors
/// The codec's own.
pub fn serialize<S: Serializer>(bytes: &[u8], to: S) -> Result<S::Ok, S::Error> {
    to.serialize_bytes(bytes)
}

/// Read a block.
///
/// # Errors
/// The codec's own: the block is cut off, or what stands there is no block.
pub fn deserialize<'de, D: Deserializer<'de>>(from: D) -> Result<Vec<u8>, D::Error> {
    from.deserialize_byte_buf(Reads)
}

struct Reads;

impl<'de> Visitor<'de> for Reads {
    type Value = Vec<u8>;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a block of bytes")
    }

    fn visit_bytes<E: Error>(self, bytes: &[u8]) -> Result<Vec<u8>, E> {
        Ok(bytes.to_vec())
    }

    /// (A format that names its values, as JSON, knows no block and gives the numbers one by one.)
    fn visit_seq<A: SeqAccess<'de>>(self, numbers: A) -> Result<Vec<u8>, A::Error> {
        Vec::deserialize(SeqAccessDeserializer::new(numbers))
    }
}

/// A block of bytes that is written as a value of its own (a field of a framed row).
#[derive(Clone, Copy, Debug)]
pub struct Block<'a>(pub &'a [u8]);

impl Serialize for Block<'_> {
    fn serialize<S: Serializer>(&self, to: S) -> Result<S::Ok, S::Error> {
        serialize(self.0, to)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::de::IntoDeserializer;
    use serde::de::value::{Error as Refused, SeqDeserializer, U8Deserializer};
    use std::cell::Cell;

    /// One message with a block in the middle, as a list of numbers.
    #[derive(Serialize, Deserialize, PartialEq, Debug)]
    enum List {
        Part {
            part: u32,
            bytes: Vec<u8>,
            last: bool,
        },
    }

    /// The same message, the block as a block.
    #[derive(Serialize, Deserialize, PartialEq, Debug)]
    enum Blocks {
        Part {
            part: u32,
            #[serde(with = "super")]
            bytes: Vec<u8>,
            last: bool,
        },
    }

    /// ★ G-BLOCK 1 (F8-17a, ruling PH83; the step 1 plan's §3.127): THE BYTES ARE THE SAME, whatever the block's length: each form
    /// writes the same message, and each one reads what the other wrote.
    #[test]
    fn g_block_is_the_same_bytes_as_a_list() {
        for len in [0usize, 1, 127, 128, 300, 16_383, 16_384, 40_000] {
            let bytes: Vec<u8> = (0..len).map(|k| (k * 7 % 251) as u8).collect();
            let (part, last) = (70_000, true);
            let list = List::Part {
                part,
                bytes: bytes.clone(),
                last,
            };
            let block = Blocks::Part { part, bytes, last };
            let written = postcard::to_allocvec(&list).expect("encodes");
            assert_eq!(postcard::to_allocvec(&block).expect("encodes"), written);
            assert_eq!(postcard::from_bytes::<Blocks>(&written), Ok(block));
            assert_eq!(postcard::from_bytes::<List>(&written), Ok(list));
        }
    }

    /// ★ G-BLOCK 2: A BLOCK THAT IS CUT OFF, OR THAT IS NONE, IS REFUSED. A length that nobody can hold is refused before any room is taken
    /// for it.
    #[test]
    fn g_block_that_does_not_read_is_refused() {
        let whole = postcard::to_allocvec(&Block(&[1, 2, 3])).expect("encodes");
        assert_eq!(whole, [3, 1, 2, 3]);
        let read = |bytes: &[u8]| {
            let mut from = postcard::Deserializer::from_bytes(bytes);
            deserialize(&mut from)
        };
        assert_eq!(read(&whole), Ok(vec![1, 2, 3]));
        let ended = Err(postcard::Error::DeserializeUnexpectedEnd);
        assert_eq!(read(&whole[..3]), ended);
        assert_eq!(read(&[0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 1]), ended);
        // (A format with no blocks gives the numbers one by one.)
        let numbers: SeqDeserializer<_, Refused> = vec![1u8, 2, 3].into_deserializer();
        assert_eq!(deserialize(numbers), Ok(vec![1, 2, 3]));
        let number: U8Deserializer<Refused> = 7u8.into_deserializer();
        let refused = deserialize(number).expect_err("a number is no block");
        assert_eq!(
            refused.to_string(),
            "invalid type: integer `7`, expected a block of bytes"
        );
    }

    /// A place for a message that counts how often the codec writes there.
    #[derive(Default)]
    struct Writes(usize);

    impl postcard::ser_flavors::Flavor for Writes {
        type Output = usize;

        fn try_push(&mut self, byte: u8) -> postcard::Result<()> {
            self.try_extend(&[byte])
        }

        fn try_extend(&mut self, _: &[u8]) -> postcard::Result<()> {
            self.0 += 1;
            Ok(())
        }

        fn finalize(self) -> postcard::Result<usize> {
            Ok(self.0)
        }
    }

    /// The bytes of a message, and how often the codec read some of them.
    struct Reading<'a> {
        bytes: &'a [u8],
        reads: &'a Cell<usize>,
    }

    impl<'a> postcard::de_flavors::Flavor<'a> for Reading<'a> {
        type Remainder = &'a [u8];
        type Source = &'a [u8];

        fn pop(&mut self) -> postcard::Result<u8> {
            self.try_take_n(1).map(|byte| byte[0])
        }

        fn try_take_n(&mut self, count: usize) -> postcard::Result<&'a [u8]> {
            self.reads.set(self.reads.get() + 1);
            let (taken, rest) = self.bytes.split_at(count);
            self.bytes = rest;
            Ok(taken)
        }

        fn finalize(self) -> postcard::Result<&'a [u8]> {
            Ok(self.bytes)
        }
    }

    /// ★ G-BLOCK 6: ONE BLOCK IS ONE WRITE AND ONE READ, however long it is (written after a look at the rules of this module that no gate
    /// held: each other one asks for the bytes alone, and a list has the same ones). Beside it the message has its kind, its number, the
    /// block's length and its last flag. The codec writes each number at once, and reads it byte by byte: the length of 40 000 is three.
    #[test]
    fn g_block_is_one_write_and_one_read() {
        let part = |len: usize| Blocks::Part {
            part: 7,
            bytes: vec![1; len],
            last: true,
        };
        let writes = |len: usize| {
            let written = postcard::serialize_with_flavor(&part(len), Writes::default());
            written.expect("encodes")
        };
        assert_eq!([100, 40_000].map(writes), [5, 5]);
        let reads = |len: usize| {
            let (bytes, reads) = (
                postcard::to_allocvec(&part(len)).expect("encodes"),
                Cell::new(0),
            );
            let mut from = postcard::Deserializer::from_flavor(Reading {
                bytes: &bytes,
                reads: &reads,
            });
            assert_eq!(Blocks::deserialize(&mut from), Ok(part(len)));
            assert_eq!(from.finalize(), Ok(&[][..]));
            reads.get()
        };
        assert_eq!([100, 40_000].map(reads), [5, 7]);
    }
}
