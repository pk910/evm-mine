package secp

import (
	"encoding/binary"
	"math/big"
	"testing"

	"github.com/ethereum/go-ethereum/crypto"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

var curve = crypto.S256()

// testValues returns edge values plus deterministic pseudo-random elements.
func testValues() []*big.Int {
	p := P()
	vals := []*big.Int{
		big.NewInt(0), big.NewInt(1), big.NewInt(2),
		new(big.Int).Sub(p, big.NewInt(1)),
		new(big.Int).Sub(p, big.NewInt(2)),
		new(big.Int).Rsh(p, 1),
		new(big.Int).Set(curve.Params().Gx),
		new(big.Int).Set(curve.Params().Gy),
		new(big.Int).SetUint64(0xFFFFFFFFFFFFFFFF),
		new(big.Int).Lsh(big.NewInt(1), 255),
	}

	seed := new(big.Int).SetUint64(0x9e3779b97f4a7c15)
	for i := 0; i < 48; i++ {
		seed.Mul(seed, big.NewInt(6364136223846793005))
		seed.Add(seed, big.NewInt(1442695040888963407))
		seed.Mod(seed, p)
		vals = append(vals, new(big.Int).Set(seed))
	}

	return vals
}

func modP(v *big.Int) *big.Int {
	return new(big.Int).Mod(v, P())
}

func TestFieldArithmeticVsBig(t *testing.T) {
	vals := testValues()
	p := P()

	for _, a := range vals {
		for _, b := range vals {
			fa, fb := FEFromBig(a), FEFromBig(b)

			var r FE

			r.Add(&fa, &fb)
			require.Equal(t, 0, r.Big().Cmp(modP(new(big.Int).Add(a, b))), "add(%x,%x)", a, b)

			r.Sub(&fa, &fb)
			require.Equal(t, 0, r.Big().Cmp(modP(new(big.Int).Sub(a, b))), "sub(%x,%x)", a, b)

			r.Mul(&fa, &fb)
			require.Equal(t, 0, r.Big().Cmp(modP(new(big.Int).Mul(a, b))), "mul(%x,%x)", a, b)
		}

		fa := FEFromBig(a)

		var sq, mul FE
		sq.Sqr(&fa)
		mul.Mul(&fa, &fa)
		require.Equal(t, 0, sq.Big().Cmp(modP(new(big.Int).Mul(a, a))), "sqr(%x)", a)
		require.True(t, sq.Equal(mul), "sqr != mul(a,a) for %x", a)

		var inv FE
		inv.Inv(&fa)

		if a.Sign() == 0 {
			assert.True(t, inv.IsZero())
		} else {
			require.Equal(t, 0, inv.Big().Cmp(new(big.Int).ModInverse(a, p)), "inv(%x)", a)
		}

		// in-place aliasing: r == a
		alias := fa
		alias.Mul(&alias, &alias)
		require.True(t, alias.Equal(sq))

		alias = fa
		alias.Sqr(&alias)
		require.True(t, alias.Equal(sq))

		alias = fa
		alias.Add(&alias, &alias)
		require.Equal(t, 0, alias.Big().Cmp(modP(new(big.Int).Add(a, a))))
	}
}

func TestFEHelpers(t *testing.T) {
	assert.True(t, FE{}.IsZero())
	assert.False(t, FEOne.IsZero())
	assert.True(t, FEOne.Equal(FE{1, 0, 0, 0}))

	var r FE
	r.Set(&FEOne)
	assert.True(t, r.Equal(FEOne))

	// values >= p are reduced on import
	big2p := new(big.Int).Mul(P(), big.NewInt(2))
	big2p.Add(big2p, big.NewInt(5))
	assert.Equal(t, 0, FEFromBig(big2p).Big().Cmp(big.NewInt(5)))
}

func TestWireRoundTrip(t *testing.T) {
	for _, v := range testValues() {
		fe := FEFromBig(v)

		var le, be [32]byte
		fe.PutLE32(le[:])
		fe.PutBE32(be[:])

		assert.Equal(t, fe, FEFromLE32(le[:]))
		assert.Equal(t, 0, new(big.Int).SetBytes(be[:]).Cmp(modP(v)))

		for i := 0; i < 32; i++ {
			assert.Equal(t, le[i], be[31-i])
		}
	}
}

func affineFromCurve(x, y *big.Int) Affine {
	return Affine{X: FEFromBig(x), Y: FEFromBig(y)}
}

func TestPointArithmeticVsCurve(t *testing.T) {
	gx, gy := curve.Params().Gx, curve.Params().Gy
	g := affineFromCurve(gx, gy)

	for _, k := range []int64{1, 2, 3, 5, 7, 12345, 9999991, 1 << 40} {
		bx, by := curve.ScalarBaseMult(big.NewInt(k).Bytes())
		p := JacFromAffine(affineFromCurve(bx, by))

		// doubling
		var d Jac
		d.Double(&p)
		wx, wy := curve.Double(bx, by)
		got := d.ToAffine()
		require.Equal(t, 0, got.X.Big().Cmp(wx), "double k=%d", k)
		require.Equal(t, 0, got.Y.Big().Cmp(wy), "double k=%d", k)

		// mixed add p + G
		var s Jac
		s.AddMixed(&p, &g)
		wx, wy = curve.Add(bx, by, gx, gy)
		got = s.ToAffine()
		require.Equal(t, 0, got.X.Big().Cmp(wx), "add k=%d", k)
		require.Equal(t, 0, got.Y.Big().Cmp(wy), "add k=%d", k)

		// in-place: r == p
		inplace := p
		inplace.AddMixed(&inplace, &g)
		require.Equal(t, s, inplace)

		inplace = p
		inplace.Double(&inplace)
		require.Equal(t, d, inplace)

		// p + p via mixed add must equal doubling
		pa := affineFromCurve(bx, by)

		var dbl Jac
		dbl.AddMixed(&p, &pa)
		require.Equal(t, d.ToAffine(), dbl.ToAffine(), "p+p k=%d", k)

		// p + (-p) is infinity
		neg := Affine{X: pa.X}
		neg.Y.Sub(&FE{}, &pa.Y)

		var inf Jac
		inf.AddMixed(&p, &neg)
		assert.True(t, inf.IsInfinity(), "p-p k=%d", k)
	}
}

func TestInfinity(t *testing.T) {
	inf := Infinity()
	assert.True(t, inf.IsInfinity())
	assert.Equal(t, Affine{}, inf.ToAffine())

	var d Jac
	d.Double(&inf)
	assert.True(t, d.IsInfinity())

	g := affineFromCurve(curve.Params().Gx, curve.Params().Gy)

	var s Jac
	s.AddMixed(&inf, &g)
	assert.False(t, s.IsInfinity())
	assert.Equal(t, g, s.ToAffine())
	assert.True(t, s.Z.Equal(FEOne))

	// Y == 0 doubles to infinity
	y0 := Jac{X: FEOne, Z: FEOne}
	d.Double(&y0)
	assert.True(t, d.IsInfinity())
}

func TestBatchInverse(t *testing.T) {
	vals := testValues()
	elems := make([]FE, 0, len(vals))
	for _, v := range vals {
		if v.Sign() != 0 {
			elems = append(elems, FEFromBig(v))
		}
	}

	for _, n := range []int{0, 1, 2, 7, len(elems)} {
		dst := make([]FE, n)
		copy(dst, elems[:n])
		scratch := make([]FE, n)

		BatchInverse(dst, scratch)

		for i := 0; i < n; i++ {
			var want FE
			want.Inv(&elems[i])
			require.True(t, dst[i].Equal(want), "n=%d i=%d", n, i)
		}
	}
}

func TestAffineAddWithInverse(t *testing.T) {
	gx, gy := curve.Params().Gx, curve.Params().Gy

	const n = 32

	// P0 = 1000*G, Q_i = i*G (i = 1..n), expected P0 + Q_i from the curve.
	p0x, p0y := curve.ScalarBaseMult(big.NewInt(1000).Bytes())
	p0 := affineFromCurve(p0x, p0y)

	qs := make([]Affine, n)
	deltas := make([]FE, n)
	for i := 0; i < n; i++ {
		qx, qy := curve.ScalarBaseMult(big.NewInt(int64(i + 1)).Bytes())
		qs[i] = affineFromCurve(qx, qy)
		deltas[i].Sub(&qs[i].X, &p0.X)
	}

	BatchInverse(deltas, make([]FE, n))

	for i := 0; i < n; i++ {
		got := AffineAddWithInverse(&p0, &qs[i], &deltas[i])
		qx, qy := curve.ScalarBaseMult(big.NewInt(int64(i + 1)).Bytes())
		wx, wy := curve.Add(p0x, p0y, qx, qy)
		require.Equal(t, 0, got.X.Big().Cmp(wx), "i=%d", i)
		require.Equal(t, 0, got.Y.Big().Cmp(wy), "i=%d", i)
	}

	// single inverse path for G + 2G
	q2x, q2y := curve.ScalarBaseMult(big.NewInt(2).Bytes())
	g, q2 := affineFromCurve(gx, gy), affineFromCurve(q2x, q2y)

	var dx FE
	dx.Sub(&q2.X, &g.X)
	dx.Inv(&dx)

	got := AffineAddWithInverse(&g, &q2, &dx)
	wx, wy := curve.ScalarBaseMult(big.NewInt(3).Bytes())
	assert.Equal(t, 0, got.X.Big().Cmp(wx))
	assert.Equal(t, 0, got.Y.Big().Cmp(wy))
}

func TestKeccakLanes(t *testing.T) {
	for _, k := range []int64{1, 2, 77, 1 << 33} {
		x, y := curve.ScalarBaseMult(big.NewInt(k).Bytes())
		a := affineFromCurve(x, y)

		var pub [64]byte
		x.FillBytes(pub[:32])
		y.FillBytes(pub[32:])

		lanes := a.KeccakLanes()
		for i := 0; i < 8; i++ {
			assert.Equal(t, binary.LittleEndian.Uint64(pub[8*i:]), lanes[i], "k=%d lane %d", k, i)
		}

		// sanity: the lanes feed the same bytes go-ethereum hashes for the address
		var back [64]byte
		for i := 0; i < 8; i++ {
			binary.LittleEndian.PutUint64(back[8*i:], lanes[i])
		}

		assert.Equal(t, pub, back)
	}
}

func benchPoints(b *testing.B) (Jac, Affine) {
	b.Helper()

	px, py := curve.ScalarBaseMult(big.NewInt(1000).Bytes())
	qx, qy := curve.ScalarBaseMult(big.NewInt(7).Bytes())

	return JacFromAffine(affineFromCurve(px, py)), affineFromCurve(qx, qy)
}

func BenchmarkMul(b *testing.B) {
	a := FEFromBig(curve.Params().Gx)
	c := FEFromBig(curve.Params().Gy)

	var r FE
	for i := 0; i < b.N; i++ {
		r.Mul(&a, &c)
	}
}

func BenchmarkSqr(b *testing.B) {
	a := FEFromBig(curve.Params().Gx)

	var r FE
	for i := 0; i < b.N; i++ {
		r.Sqr(&a)
	}
}

func BenchmarkInv(b *testing.B) {
	a := FEFromBig(curve.Params().Gx)

	var r FE
	for i := 0; i < b.N; i++ {
		r.Inv(&a)
	}
}

func BenchmarkAddMixed(b *testing.B) {
	p, q := benchPoints(b)

	var r Jac
	for i := 0; i < b.N; i++ {
		r.AddMixed(&p, &q)
	}
}

func BenchmarkAffineAddWithInverse(b *testing.B) {
	pj, q := benchPoints(b)
	p := pj.ToAffine()

	var dx FE
	dx.Sub(&q.X, &p.X)
	dx.Inv(&dx)

	var r Affine
	for i := 0; i < b.N; i++ {
		r = AffineAddWithInverse(&p, &q, &dx)
	}

	_ = r
}

func BenchmarkBatchInverse256(b *testing.B) {
	base := FEFromBig(curve.Params().Gx)
	src := make([]FE, 256)
	for i := range src {
		src[i] = base
		src[i][0] += uint64(i + 1)
	}

	dst := make([]FE, 256)
	scratch := make([]FE, 256)

	b.ResetTimer()

	for i := 0; i < b.N; i++ {
		copy(dst, src)
		BatchInverse(dst, scratch)
	}
}
