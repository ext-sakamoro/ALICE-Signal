//! Golden Ed25519 verdicts of `batch_verify`
//!
//! The keys, signatures and messages come from an implementation of RFC 8032
//! written from the RFC (integers modulo p, no curve library), itself checked
//! against RFC 8032 section 7.1 TEST 1 and TEST 2. They pin which items are
//! accepted, so a change of the signature library shows here when it changes
//! a verdict.

use alice_signal::batch_verify::{count_failing, verify_all_individual, verify_batch, BatchItem};
use ed25519_dalek::{Signature, VerifyingKey};

fn bytes<const N: usize>(hex: &str) -> [u8; N] {
    assert_eq!(hex.len(), 2 * N, "golden of another length");
    let mut out = [0u8; N];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex");
    }
    out
}

/// The item built from bytes: the one place that names the signature library.
fn item<'a>(public_key: &str, message: &'a [u8], signature: &[u8; 64]) -> BatchItem<'a> {
    BatchItem::new(
        message,
        Signature::from_bytes(signature),
        VerifyingKey::from_bytes(&bytes(public_key)).expect("a key on the curve"),
    )
}

/// (public key, message, signature)
fn goldens() -> Vec<(&'static str, Vec<u8>, [u8; 64])> {
    GOLDENS
        .iter()
        .map(|(key, message, signature)| {
            let message = (0..message.len() / 2)
                .map(|i| u8::from_str_radix(&message[2 * i..2 * i + 2], 16).expect("hex"))
                .collect();
            (*key, message, bytes(signature))
        })
        .collect()
}

const GOLDENS: &[(&str, &str, &str)] = &[
    // RFC 8032 section 7.1 TEST 1, TEST 2, TEST 3
    (
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        "",
        concat!(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155",
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        ),
    ),
    (
        "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        "72",
        concat!(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da",
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
        ),
    ),
    (
        "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
        "af82",
        concat!(
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac",
            "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
        ),
    ),
    // the key of RFC 8032 TEST 2 over a longer message
    (
        "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9fa0a1a2a3a4a5a6a7a8a9aaabacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbdbebfc0c1c2c3c4c5c6c7",
        concat!("2a0c455a60437588653c300e8834ca93e40dbe9c5e70ad29254d3c6faef8b6b3","4f674ae7b23094c69e756246cfb84075a4d6cc4988b53404fa4ea985e3c1ce00"),
    ),
];

#[test]
fn golden_items_verify_one_by_one_and_together() {
    let goldens = goldens();
    let items: Vec<BatchItem> = goldens
        .iter()
        .map(|(key, message, signature)| item(key, message, signature))
        .collect();
    assert_eq!(items.len(), 4);
    for one in &items {
        assert!(one.verify_individual());
    }
    assert!(verify_all_individual(&items));
    // every length of the list, below and at the number of items
    for n in 0..=items.len() {
        assert!(verify_batch(&items[..n]), "{n} items");
        assert_eq!(count_failing(&items[..n]), 0, "{n} items");
    }
}

#[test]
fn one_wrong_item_fails_the_list_wherever_it_stands() {
    let goldens = goldens();
    let mut compared = 0;
    for bad in 0..goldens.len() {
        let items: Vec<BatchItem> = goldens
            .iter()
            .enumerate()
            .map(|(i, (key, message, signature))| {
                let mut signature = *signature;
                if i == bad {
                    signature[40] ^= 1;
                }
                item(key, message, &signature)
            })
            .collect();
        assert!(!verify_batch(&items), "item {bad}");
        assert!(!verify_all_individual(&items), "item {bad}");
        assert_eq!(count_failing(&items), 1, "item {bad}");
        compared += 1;
    }
    assert_eq!(compared, 4);
}

#[test]
fn every_flipped_signature_bit_is_refused() {
    let goldens = goldens();
    let (key, message, signature) = &goldens[2];
    let mut compared = 0;
    for bit in 0..512 {
        let mut signature = *signature;
        signature[bit / 8] ^= 1 << (bit % 8);
        assert!(
            !item(key, message, &signature).verify_individual(),
            "bit {bit}"
        );
        compared += 1;
    }
    assert_eq!(compared, 512);
}

#[test]
fn an_unreduced_s_is_refused() {
    // the group order added to S of RFC 8032 TEST 3
    let goldens = goldens();
    let (key, message, _) = &goldens[2];
    let signature = bytes(concat!(
        "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac",
        "05d391b0a77904e98404ef037747a56e4a7c15e9716ed28dc027beceea1ec41a"
    ));
    assert!(!item(key, message, &signature).verify_individual());
}

#[test]
fn a_small_order_r_is_accepted() {
    // R is the identity point and S = k * a: S*B = R + k*A holds, and the check
    // used here (not the strict one) has no rule against a small-order R
    let signature = bytes(concat!(
        "0100000000000000000000000000000000000000000000000000000000000000",
        "f0a69ddebb802c89e405561d3315c191f2a6a984f8b7999f1f271e28c0a9850d"
    ));
    assert!(item(
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        b"small order R",
        &signature
    )
    .verify_individual());
}

#[test]
fn a_small_order_key_accepts_every_message() {
    // the identity point as the key with R = B, S = 1: S*B = R + k*A for every message
    let key = "0100000000000000000000000000000000000000000000000000000000000000";
    let mut signature = [0u8; 64];
    signature[0] = 0x58;
    signature[1..32].fill(0x66);
    signature[32] = 1;
    for message in [&b""[..], b"one", b"another"] {
        assert!(item(key, message, &signature).verify_individual());
    }
}
