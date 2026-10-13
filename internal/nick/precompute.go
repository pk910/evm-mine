package nick

import (
	"fmt"
	"math/big"

	"github.com/ethereum/go-ethereum/common"
	"github.com/ethereum/go-ethereum/crypto"

	"github.com/pk910/evm-mine/internal/search"
)

// secp256k1 curve parameters (via go-ethereum's curve implementation).
var (
	secpCurve = crypto.S256()
	secpN     = secpCurve.Params().N
	secpP     = secpCurve.Params().P
	secpB     = secpCurve.Params().B
)

// Comb table geometry for the 64-bit counter k used by the devices.
//
// k*D is evaluated as the sum over the 8 byte-windows w of table[w][byte_w(k)]
// where table[w][b] = (b << (8*w)) * D. Digit 0 is the point at infinity and
// is stored as all zeros (the kernels skip it).
const (
	combWindows    = search.NickCombWindows
	combEntries    = search.NickCombEntries
	feBytes        = 32 // bytes per field element (little-endian on the wire)
	combEntryBytes = search.NickCombEntryBytes
)

// Precompute holds everything derived once per search run from the fixed
// (sighash z, signature r, base s, recovery id) so that a device only has to
// add k*D to Q_base for candidate k (signature s = SBase + k).
type Precompute struct {
	SBase *big.Int // base signature s for k=0; winning s = SBase + k
	R     *big.Int // signature r (fixed)

	QBaseX, QBaseY *big.Int // affine Q_base = recovered pubkey at s = SBase
	DX, DY         *big.Int // affine D = r^-1 * R

	// Wire formats consumed by the devices (little-endian field elements).
	QBase  [search.NickQBaseBytes]byte // X(32) || Y(32)
	DTable []byte                      // search.NickTableBytes
}

// recoverRPoint reconstructs the curve point R from the signature r and the
// recovery id. recid bit 0 selects the y parity (0 = even, Ethereum v=27),
// bit 1 selects the x = r + N variant.
func recoverRPoint(r *big.Int, recid int) (x, y *big.Int, err error) {
	if recid < 0 || recid > 3 {
		return nil, nil, fmt.Errorf("recovery id %d out of range", recid)
	}

	x = new(big.Int).Set(r)
	if recid >= 2 {
		x.Add(x, secpN)
	}

	if x.Sign() <= 0 || x.Cmp(secpP) >= 0 {
		return nil, nil, fmt.Errorf("r out of field range")
	}

	// y^2 = x^3 + b (b = 7 for secp256k1)
	y2 := new(big.Int).Exp(x, big.NewInt(3), secpP)
	y2.Add(y2, secpB)
	y2.Mod(y2, secpP)

	// secp256k1's p = 3 (mod 4), so sqrt(a) = a^((p+1)/4) mod p.
	exp := new(big.Int).Add(secpP, big.NewInt(1))
	exp.Rsh(exp, 2)
	y = new(big.Int).Exp(y2, exp, secpP)

	// Verify it is an actual square root (r must be a valid x-coordinate).
	chk := new(big.Int).Mul(y, y)
	chk.Mod(chk, secpP)

	if chk.Cmp(y2) != 0 {
		return nil, nil, fmt.Errorf("r is not a valid curve x-coordinate")
	}

	// Select the root whose parity matches recid bit 0.
	if (y.Bit(0) == 1) != (recid&1 == 1) {
		y.Sub(secpP, y)
	}

	return x, y, nil
}

// NewPrecompute derives the run constants from the fixed sighash, signature
// parameters and recovery id (0 for v=27, 1 for v=28).
//
// ECDSA recovery: Q = r^-1 (s*R - z*G) = u1*G + u2*R with
// u1 = -z*r^-1 mod n and u2 = s*r^-1 mod n. With s = SBase + k this is
// Q = Q_base + k*D where D = r^-1*R.
func NewPrecompute(sighash []byte, r, sBase *big.Int, recid int) (*Precompute, error) {
	if len(sighash) != 32 {
		return nil, fmt.Errorf("sighash must be 32 bytes, got %d", len(sighash))
	}

	if r == nil || r.Sign() <= 0 || r.Cmp(secpN) >= 0 {
		return nil, fmt.Errorf("r out of group range")
	}

	if sBase == nil || sBase.Sign() <= 0 || sBase.Cmp(secpN) >= 0 {
		return nil, fmt.Errorf("s base out of group range")
	}

	rx, ry, err := recoverRPoint(r, recid)
	if err != nil {
		return nil, err
	}

	rInv := new(big.Int).ModInverse(r, secpN)
	if rInv == nil {
		return nil, fmt.Errorf("r not invertible mod n")
	}

	z := new(big.Int).SetBytes(sighash)

	// u1 = -z * rInv mod n
	u1 := new(big.Int).Mul(z, rInv)
	u1.Neg(u1)
	u1.Mod(u1, secpN)

	// u2 = sBase * rInv mod n
	u2 := new(big.Int).Mul(sBase, rInv)
	u2.Mod(u2, secpN)

	// Q_base = u1*G + u2*R
	p0x, p0y := secpCurve.ScalarBaseMult(u1.Bytes())
	qrx, qry := secpCurve.ScalarMult(rx, ry, u2.Bytes())
	qbx, qby := secpCurve.Add(p0x, p0y, qrx, qry)

	// D = rInv * R
	dx, dy := secpCurve.ScalarMult(rx, ry, rInv.Bytes())

	p := &Precompute{
		SBase:  new(big.Int).Set(sBase),
		R:      new(big.Int).Set(r),
		QBaseX: qbx, QBaseY: qby,
		DX: dx, DY: dy,
	}
	putFE(p.QBase[0:feBytes], qbx)
	putFE(p.QBase[feBytes:], qby)
	p.DTable = p.buildDTable()

	return p, nil
}

// buildDTable precomputes the 8-window comb table for D.
func (p *Precompute) buildDTable() []byte {
	table := make([]byte, search.NickTableBytes)

	for w := 0; w < combWindows; w++ {
		// base = D * 2^(8*w)  (so digit b in this window contributes b*base)
		shift := uint(8 * w)
		baseScalar := new(big.Int).Lsh(big.NewInt(1), shift)
		bx, by := secpCurve.ScalarMult(p.DX, p.DY, baseScalar.Bytes())

		// Accumulate b*base for b = 1..255 by repeated addition.
		var accX, accY *big.Int // nil == point at infinity (digit 0)

		for b := 1; b < combEntries; b++ {
			if accX == nil {
				accX, accY = new(big.Int).Set(bx), new(big.Int).Set(by)
			} else {
				accX, accY = secpCurve.Add(accX, accY, bx, by)
			}

			off := (w*combEntries + b) * combEntryBytes
			putFE(table[off:off+feBytes], accX)
			putFE(table[off+feBytes:off+combEntryBytes], accY)
		}
		// digit 0 entry left as zeros (point at infinity)
	}

	return table
}

// PubForK returns the affine recovered public key for candidate k:
// Q_base + k*D. This is the host reference used to validate the devices.
func (p *Precompute) PubForK(k uint64) (x, y *big.Int) {
	if k == 0 {
		return new(big.Int).Set(p.QBaseX), new(big.Int).Set(p.QBaseY)
	}

	kx, ky := secpCurve.ScalarMult(p.DX, p.DY, new(big.Int).SetUint64(k).Bytes())

	return secpCurve.Add(p.QBaseX, p.QBaseY, kx, ky)
}

// pubForKViaTable reconstructs k*D from the comb table (host check that the
// uploaded table matches the kernels' expected arithmetic), then adds Q_base.
func (p *Precompute) pubForKViaTable(k uint64) (x, y *big.Int) {
	var accX, accY *big.Int

	for w := 0; w < combWindows; w++ {
		b := int((k >> (8 * uint(w))) & 0xff)
		if b == 0 {
			continue
		}

		off := (w*combEntries + b) * combEntryBytes
		ex := feFromBytes(p.DTable[off : off+feBytes])
		ey := feFromBytes(p.DTable[off+feBytes : off+combEntryBytes])

		if accX == nil {
			accX, accY = ex, ey
		} else {
			accX, accY = secpCurve.Add(accX, accY, ex, ey)
		}
	}

	if accX == nil {
		return new(big.Int).Set(p.QBaseX), new(big.Int).Set(p.QBaseY)
	}

	return secpCurve.Add(p.QBaseX, p.QBaseY, accX, accY)
}

// AddressForCounter returns the contract address for candidate k using the
// pure big.Int model (Q_base + k*D). It is the reference for device
// conformance tests and is independent of the limb-level kernel math.
func (p *Precompute) AddressForCounter(k uint64) [20]byte {
	x, y := p.PubForK(k)
	sender := SenderFromPub(x, y)

	return crypto.CreateAddress(sender, 0)
}

// SenderFromPub derives the EOA address from an affine public key:
// keccak256(X || Y)[12:].
func SenderFromPub(x, y *big.Int) common.Address {
	var buf [64]byte
	x.FillBytes(buf[0:32])
	y.FillBytes(buf[32:64])
	h := crypto.Keccak256(buf[:])

	var a common.Address
	copy(a[:], h[12:])

	return a
}

// putFE writes v as a 32-byte little-endian field element (4 u64 limbs, least
// significant limb first) -- the layout the devices load.
func putFE(dst []byte, v *big.Int) {
	var be [32]byte
	v.FillBytes(be[:])

	for i := 0; i < 32; i++ {
		dst[i] = be[31-i]
	}
}

// feFromBytes is the inverse of putFE.
func feFromBytes(src []byte) *big.Int {
	var be [32]byte
	for i := 0; i < 32; i++ {
		be[i] = src[31-i]
	}

	return new(big.Int).SetBytes(be[:])
}
