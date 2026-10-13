// Package secp implements secp256k1 field and point arithmetic on 4x64-bit
// little-endian limbs. It is a Go port of the exact algorithms used by the
// GPU kernels (reduction via p = 2^256 - C with C = 0x1000003D1, Comba
// multiplication, a dedicated squaring, an LSB-first square-and-multiply
// inverse, dbl-2009-l doubling and madd-2007-bl mixed addition), so the CPU
// backend produces bit-identical intermediate values and can serve as the
// reference for the kernels.
package secp

import (
	"encoding/binary"
	"math/big"
	"math/bits"
)

// reduceC is C in p = 2^256 - C (C = 2^32 + 977).
const reduceC uint64 = 0x1000003D1

// FE is a field element modulo p, stored as four little-endian 64-bit limbs
// (limb 0 is least significant). Values are kept fully reduced (< p).
type FE [4]uint64

var (
	// FEOne is the multiplicative identity.
	FEOne = FE{1, 0, 0, 0}

	pLimbs  = FE{0xFFFFFFFEFFFFFC2F, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF}
	pMinus2 = FE{0xFFFFFFFEFFFFFC2D, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF}
	pBig    = pLimbs.Big()
)

// P returns the field modulus as a big.Int (a fresh copy).
func P() *big.Int {
	return new(big.Int).Set(pBig)
}

// FEFromBig reduces v modulo p and converts it to limbs.
func FEFromBig(v *big.Int) FE {
	var be [32]byte
	new(big.Int).Mod(v, pBig).FillBytes(be[:])

	var r FE
	for i := 0; i < 4; i++ {
		r[i] = binary.BigEndian.Uint64(be[24-8*i:])
	}

	return r
}

// Big converts the element to a big.Int.
func (a FE) Big() *big.Int {
	var be [32]byte
	a.PutBE32(be[:])

	return new(big.Int).SetBytes(be[:])
}

// FEFromLE32 reads the 32-byte little-endian wire format (limb 0 first) used
// by the comb table and Q_base buffers.
func FEFromLE32(b []byte) FE {
	var r FE
	for i := 0; i < 4; i++ {
		r[i] = binary.LittleEndian.Uint64(b[8*i:])
	}

	return r
}

// PutLE32 writes the 32-byte little-endian wire format into dst.
func (a FE) PutLE32(dst []byte) {
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint64(dst[8*i:], a[i])
	}
}

// PutBE32 writes the canonical 32-byte big-endian encoding into dst.
func (a FE) PutBE32(dst []byte) {
	for i := 0; i < 4; i++ {
		binary.BigEndian.PutUint64(dst[8*i:], a[3-i])
	}
}

// IsZero reports whether a == 0.
func (a FE) IsZero() bool {
	return a[0]|a[1]|a[2]|a[3] == 0
}

// Equal reports whether a == b.
func (a FE) Equal(b FE) bool {
	return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3]
}

// Set copies a into r.
func (r *FE) Set(a *FE) {
	*r = *a
}

func feGEP(a *FE) bool {
	for i := 3; i >= 0; i-- {
		if a[i] != pLimbs[i] {
			return a[i] > pLimbs[i]
		}
	}

	return true
}

func condSubP(r *FE) {
	for feGEP(r) {
		var br uint64
		r[0], br = bits.Sub64(r[0], pLimbs[0], 0)
		r[1], br = bits.Sub64(r[1], pLimbs[1], br)
		r[2], br = bits.Sub64(r[2], pLimbs[2], br)
		r[3], _ = bits.Sub64(r[3], pLimbs[3], br)
	}
}

// foldCarry folds a carry out of bit 256 back in (2^256 == C mod p).
func foldCarry(r *FE, carry uint64) {
	for carry != 0 {
		add := carry * reduceC

		var c uint64
		r[0], c = bits.Add64(r[0], add, 0)
		r[1], c = bits.Add64(r[1], 0, c)
		r[2], c = bits.Add64(r[2], 0, c)
		r[3], c = bits.Add64(r[3], 0, c)
		carry = c
	}
}

// Add sets r = a + b mod p.
func (r *FE) Add(a, b *FE) {
	var c uint64
	r[0], c = bits.Add64(a[0], b[0], 0)
	r[1], c = bits.Add64(a[1], b[1], c)
	r[2], c = bits.Add64(a[2], b[2], c)
	r[3], c = bits.Add64(a[3], b[3], c)
	foldCarry(r, c)
	condSubP(r)
}

// Sub sets r = a - b mod p.
func (r *FE) Sub(a, b *FE) {
	var br uint64
	r[0], br = bits.Sub64(a[0], b[0], 0)
	r[1], br = bits.Sub64(a[1], b[1], br)
	r[2], br = bits.Sub64(a[2], b[2], br)
	r[3], br = bits.Sub64(a[3], b[3], br)

	if br != 0 {
		// adding p == subtracting C (mod 2^256); cannot borrow again
		var b2 uint64
		r[0], b2 = bits.Sub64(r[0], reduceC, 0)
		r[1], b2 = bits.Sub64(r[1], 0, b2)
		r[2], b2 = bits.Sub64(r[2], 0, b2)
		r[3], _ = bits.Sub64(r[3], 0, b2)
	}
}

// mulScalar5 computes (a0..a3) * c into five limbs; c < 2^34.
func mulScalar5(out *[5]uint64, a0, a1, a2, a3, c uint64) {
	var cc uint64

	hi, lo := bits.Mul64(a0, c)
	out[0] = lo
	carry := hi

	hi, lo = bits.Mul64(a1, c)
	out[1], cc = bits.Add64(lo, carry, 0)
	carry = hi + cc

	hi, lo = bits.Mul64(a2, c)
	out[2], cc = bits.Add64(lo, carry, 0)
	carry = hi + cc

	hi, lo = bits.Mul64(a3, c)
	out[3], cc = bits.Add64(lo, carry, 0)
	carry = hi + cc

	out[4] = carry
}

// reduce reduces a 512-bit product t[0..7] modulo p into r.
func reduce(r *FE, t *[8]uint64) {
	var hiC [5]uint64
	mulScalar5(&hiC, t[4], t[5], t[6], t[7], reduceC)

	var (
		m  [5]uint64
		cc uint64
	)

	m[0], cc = bits.Add64(t[0], hiC[0], 0)
	m[1], cc = bits.Add64(t[1], hiC[1], cc)
	m[2], cc = bits.Add64(t[2], hiC[2], cc)
	m[3], cc = bits.Add64(t[3], hiC[3], cc)
	m[4] = hiC[4] + cc

	hi, lo := bits.Mul64(m[4], reduceC)
	r[0], cc = bits.Add64(m[0], lo, 0)
	r[1], cc = bits.Add64(m[1], hi, cc)
	r[2], cc = bits.Add64(m[2], 0, cc)
	r[3], cc = bits.Add64(m[3], 0, cc)
	foldCarry(r, cc)
	condSubP(r)
}

// acc3 adds the 128-bit product (ph, pl) into the three-word accumulator.
func acc3(c0, c1, c2, ph, pl uint64) (uint64, uint64, uint64) {
	var carry uint64
	c0, carry = bits.Add64(c0, pl, 0)
	c1, carry = bits.Add64(c1, ph, carry)
	c2 += carry

	return c0, c1, c2
}

// Mul sets r = a * b mod p using Comba (column-wise) multiplication.
func (r *FE) Mul(a, b *FE) {
	var (
		t          [8]uint64
		c0, c1, c2 uint64
		ph, pl     uint64
	)

	// column 0
	ph, pl = bits.Mul64(a[0], b[0])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	t[0] = c0
	c0, c1, c2 = c1, c2, 0

	// column 1
	ph, pl = bits.Mul64(a[0], b[1])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	ph, pl = bits.Mul64(a[1], b[0])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	t[1] = c0
	c0, c1, c2 = c1, c2, 0

	// column 2
	ph, pl = bits.Mul64(a[0], b[2])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	ph, pl = bits.Mul64(a[1], b[1])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	ph, pl = bits.Mul64(a[2], b[0])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	t[2] = c0
	c0, c1, c2 = c1, c2, 0

	// column 3
	ph, pl = bits.Mul64(a[0], b[3])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	ph, pl = bits.Mul64(a[1], b[2])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	ph, pl = bits.Mul64(a[2], b[1])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	ph, pl = bits.Mul64(a[3], b[0])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	t[3] = c0
	c0, c1, c2 = c1, c2, 0

	// column 4
	ph, pl = bits.Mul64(a[1], b[3])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	ph, pl = bits.Mul64(a[2], b[2])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	ph, pl = bits.Mul64(a[3], b[1])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	t[4] = c0
	c0, c1, c2 = c1, c2, 0

	// column 5
	ph, pl = bits.Mul64(a[2], b[3])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	ph, pl = bits.Mul64(a[3], b[2])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	t[5] = c0
	c0, c1, c2 = c1, c2, 0

	// column 6
	ph, pl = bits.Mul64(a[3], b[3])
	c0, c1, _ = acc3(c0, c1, c2, ph, pl)
	t[6] = c0
	t[7] = c1

	reduce(r, &t)
}

// Sqr sets r = a * a mod p. Off-diagonal products are accumulated twice so
// only ten multiplications are needed instead of sixteen.
func (r *FE) Sqr(a *FE) {
	var (
		t          [8]uint64
		c0, c1, c2 uint64
		ph, pl     uint64
	)

	// column 0: a0*a0
	ph, pl = bits.Mul64(a[0], a[0])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	t[0] = c0
	c0, c1, c2 = c1, c2, 0

	// column 1: 2*a0*a1
	ph, pl = bits.Mul64(a[0], a[1])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	t[1] = c0
	c0, c1, c2 = c1, c2, 0

	// column 2: 2*a0*a2 + a1*a1
	ph, pl = bits.Mul64(a[0], a[2])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	ph, pl = bits.Mul64(a[1], a[1])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	t[2] = c0
	c0, c1, c2 = c1, c2, 0

	// column 3: 2*a0*a3 + 2*a1*a2
	ph, pl = bits.Mul64(a[0], a[3])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	ph, pl = bits.Mul64(a[1], a[2])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	t[3] = c0
	c0, c1, c2 = c1, c2, 0

	// column 4: 2*a1*a3 + a2*a2
	ph, pl = bits.Mul64(a[1], a[3])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	ph, pl = bits.Mul64(a[2], a[2])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	t[4] = c0
	c0, c1, c2 = c1, c2, 0

	// column 5: 2*a2*a3
	ph, pl = bits.Mul64(a[2], a[3])
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	c0, c1, c2 = acc3(c0, c1, c2, ph, pl)
	t[5] = c0
	c0, c1, c2 = c1, c2, 0

	// column 6: a3*a3
	ph, pl = bits.Mul64(a[3], a[3])
	c0, c1, _ = acc3(c0, c1, c2, ph, pl)
	t[6] = c0
	t[7] = c1

	reduce(r, &t)
}

// Inv sets r = a^(p-2) mod p (the inverse of a; 0 maps to 0) with an
// LSB-first square-and-multiply exponentiation, exactly as the kernels do.
func (r *FE) Inv(a *FE) {
	acc := FEOne
	base := *a

	for i := 0; i < 256; i++ {
		if (pMinus2[i/64]>>(uint(i)%64))&1 == 1 {
			acc.Mul(&acc, &base)
		}

		base.Sqr(&base)
	}

	*r = acc
}

// BatchInverse replaces every element of dst with its inverse using a single
// field inversion (Montgomery's trick). scratch must hold at least len(dst)
// elements and is overwritten. Elements must be non-zero.
func BatchInverse(dst []FE, scratch []FE) {
	n := len(dst)
	if n == 0 {
		return
	}

	// scratch[i] = dst[0] * ... * dst[i-1]
	acc := FEOne
	for i := 0; i < n; i++ {
		scratch[i] = acc
		acc.Mul(&acc, &dst[i])
	}

	var inv FE
	inv.Inv(&acc)

	for i := n - 1; i >= 0; i-- {
		var invI FE
		invI.Mul(&inv, &scratch[i]) // 1/dst[i]
		inv.Mul(&inv, &dst[i])      // peel off dst[i]
		dst[i] = invI
	}
}
