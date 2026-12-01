//! Ed25519 verification of a list of signed messages.
//!
//! Every item is verified on its own with `alice_sign::PublicKey::verify`; there
//! is no combined check of several signatures. [`verify_batch`] answers whether
//! all items pass, [`count_failing`] how many do not.
//!
//! The check is the one of `ed25519-dalek` `verify`, not the strict one: a
//! signature whose R is a small-order point can pass. A key of small order, in a
//! non-canonical encoding or off the curve never becomes an item:
//! `alice_sign::PublicKey::from_bytes` refuses it.

#![allow(clippy::doc_markdown)]

use alice_sign::{PublicKey, Signature};

// ---------------------------------------------------------------------------
// BatchItem
// ---------------------------------------------------------------------------

/// One `(message, signature, public-key)` triple to be verified.
#[derive(Debug, Clone)]
pub struct BatchItem<'a> {
    /// The message that was signed.
    pub message: &'a [u8],
    /// The `Ed25519` signature (64 bytes).
    pub signature: Signature,
    /// The public key of the signer, checked when it was read.
    pub public_key: PublicKey,
}

impl<'a> BatchItem<'a> {
    /// Construct a new batch item.
    #[must_use]
    pub const fn new(message: &'a [u8], signature: Signature, public_key: PublicKey) -> Self {
        Self {
            message,
            signature,
            public_key,
        }
    }

    /// Verify this item.
    #[must_use]
    pub fn verify_individual(&self) -> bool {
        self.public_key.verify(self.message, &self.signature)
    }
}

// ---------------------------------------------------------------------------
// Batch API
// ---------------------------------------------------------------------------

/// Verify every item on its own, returning `true` iff all items pass.
#[must_use]
pub fn verify_all_individual(items: &[BatchItem<'_>]) -> bool {
    items.iter().all(BatchItem::verify_individual)
}

/// Verify a list of items, returning `true` iff every signature is valid.
///
/// Verifies each item, as [`verify_all_individual`].
#[must_use]
pub fn verify_batch(items: &[BatchItem<'_>]) -> bool {
    verify_all_individual(items)
}

/// Count the number of failing signatures in a list.
///
/// Because [`verify_batch`] can only report "all ok" or "at least one
/// fail", callers who need to identify the failing item may call this
/// helper after a failure.
#[must_use]
pub fn count_failing(items: &[BatchItem<'_>]) -> usize {
    items.iter().filter(|i| !i.verify_individual()).count()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use alice_sign::KeyPair;

    fn make_key(seed: u8) -> KeyPair {
        KeyPair::from_seed(&[seed; 32])
    }

    fn make_item(seed: u8, msg: &[u8]) -> BatchItem<'_> {
        let sk = make_key(seed);
        let sig = sk.sign(msg);
        let vk = sk.public();
        BatchItem::new(msg, sig, vk)
    }

    #[test]
    fn single_item_verifies_individually() {
        let item = make_item(1, b"hello");
        assert!(item.verify_individual());
    }

    #[test]
    fn tampered_message_fails_individual_verify() {
        let sk = make_key(1);
        let sig = sk.sign(b"original");
        let vk = sk.public();
        let item = BatchItem::new(b"tampered", sig, vk);
        assert!(!item.verify_individual());
    }

    #[test]
    fn foreign_key_fails_verify() {
        let sk = make_key(1);
        let attacker = make_key(2);
        let sig = attacker.sign(b"msg");
        let vk = sk.public();
        let item = BatchItem::new(b"msg", sig, vk);
        assert!(!item.verify_individual());
    }

    #[test]
    fn empty_batch_is_valid() {
        assert!(verify_batch(&[]));
        assert!(verify_all_individual(&[]));
    }

    #[test]
    fn single_item_list_verifies() {
        let items = [make_item(1, b"msg")];
        assert!(verify_batch(&items));
    }

    #[test]
    fn small_batch_of_valid_items_verifies() {
        let items = [make_item(1, b"a"), make_item(1, b"b"), make_item(1, b"c")];
        assert!(verify_batch(&items));
    }

    #[test]
    fn large_batch_of_valid_items_verifies() {
        let items: Vec<BatchItem<'static>> = (0..64)
            .map(|i| {
                let sk = make_key(1);
                let msg: &'static [u8] = Box::leak(vec![i as u8; 32].into_boxed_slice());
                let sig = sk.sign(msg);
                let vk = sk.public();
                BatchItem::new(msg, sig, vk)
            })
            .collect();
        assert!(verify_batch(&items));
    }

    #[test]
    fn batch_fails_when_one_item_is_tampered() {
        let sk = make_key(1);
        let vk = sk.public();
        let items = vec![
            BatchItem::new(b"a", sk.sign(b"a"), vk),
            BatchItem::new(b"b", sk.sign(b"b"), vk),
            BatchItem::new(b"tampered", sk.sign(b"c"), vk),
            BatchItem::new(b"d", sk.sign(b"d"), vk),
        ];
        assert!(!verify_batch(&items));
    }

    #[test]
    fn count_failing_reports_exact_number() {
        let sk = make_key(1);
        let vk = sk.public();
        let items = vec![
            BatchItem::new(b"a", sk.sign(b"a"), vk),
            BatchItem::new(b"tampered", sk.sign(b"b"), vk),
            BatchItem::new(b"c", sk.sign(b"c"), vk),
            BatchItem::new(b"also_tampered", sk.sign(b"d"), vk),
        ];
        assert_eq!(count_failing(&items), 2);
    }

    #[test]
    fn heterogeneous_signers_can_batch_verify() {
        let items = vec![
            make_item(1, b"alice"),
            make_item(2, b"bob"),
            make_item(3, b"charlie"),
            make_item(4, b"dave"),
        ];
        assert!(verify_batch(&items));
    }

    #[test]
    fn three_items_verify() {
        // 3 items
        let items = [make_item(1, b"a"), make_item(1, b"b"), make_item(1, b"c")];
        assert!(verify_batch(&items));
    }
}
