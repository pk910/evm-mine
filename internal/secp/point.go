package secp

import "math/bits"

// Jac is a point in Jacobian coordinates (X/Z^2, Y/Z^3). Z == 0 denotes the
// point at infinity.
type Jac struct {
	X, Y, Z FE
}

// Affine is a point in affine coordinates.
type Affine struct {
	X, Y FE
}

// Infinity returns the point at infinity.
func Infinity() Jac {
	return Jac{}
}

// JacFromAffine lifts an affine point to Jacobian coordinates (Z = 1).
func JacFromAffine(a Affine) Jac {
	return Jac{X: a.X, Y: a.Y, Z: FEOne}
}

// IsInfinity reports whether p is the point at infinity.
func (p *Jac) IsInfinity() bool {
	return p.Z.IsZero()
}

// Double sets r = 2p (dbl-2009-l, a = 0).
func (r *Jac) Double(p *Jac) {
	if p.IsInfinity() || p.Y.IsZero() {
		*r = Jac{}

		return
	}

	var a, b, c, d, e, f, t0, t1, x3, y3, z3 FE

	a.Sqr(&p.X)
	b.Sqr(&p.Y)
	c.Sqr(&b)
	t0.Add(&p.X, &b)
	t0.Sqr(&t0)
	t0.Sub(&t0, &a)
	t0.Sub(&t0, &c)
	d.Add(&t0, &t0) // D = 2*((X+B)^2 - A - C)
	e.Add(&a, &a)
	e.Add(&e, &a) // E = 3*A
	f.Sqr(&e)
	t0.Add(&d, &d)
	x3.Sub(&f, &t0) // X3 = F - 2D
	t1.Sub(&d, &x3)
	y3.Mul(&e, &t1)
	t0.Add(&c, &c)
	t0.Add(&t0, &t0)
	t0.Add(&t0, &t0) // 8C
	y3.Sub(&y3, &t0)
	z3.Mul(&p.Y, &p.Z)
	z3.Add(&z3, &z3) // Z3 = 2YZ

	r.X, r.Y, r.Z = x3, y3, z3
}

// AddMixed sets r = p + q with q affine (madd-2007-bl), handling the
// infinity, doubling and inverse cases.
func (r *Jac) AddMixed(p *Jac, q *Affine) {
	if p.IsInfinity() {
		r.X, r.Y, r.Z = q.X, q.Y, FEOne

		return
	}

	var z1z1, u2, s2, h, hh, i, j, rr, v, t0, t1, x3, y3, z3 FE

	z1z1.Sqr(&p.Z)
	u2.Mul(&q.X, &z1z1)
	t0.Mul(&q.Y, &p.Z)
	s2.Mul(&t0, &z1z1) // S2 = Y2*Z1*Z1Z1
	h.Sub(&u2, &p.X)
	rr.Sub(&s2, &p.Y)

	if h.IsZero() {
		if rr.IsZero() {
			r.Double(p)

			return
		}

		*r = Jac{}

		return
	}

	rr.Add(&rr, &rr) // r = 2*(S2 - Y1)
	hh.Sqr(&h)
	i.Add(&hh, &hh)
	i.Add(&i, &i) // I = 4*HH
	j.Mul(&h, &i)
	v.Mul(&p.X, &i)
	x3.Sqr(&rr)
	x3.Sub(&x3, &j)
	t0.Add(&v, &v)
	x3.Sub(&x3, &t0) // X3 = r^2 - J - 2V
	t1.Sub(&v, &x3)
	y3.Mul(&rr, &t1)
	t0.Mul(&p.Y, &j)
	t0.Add(&t0, &t0)
	y3.Sub(&y3, &t0) // Y3 = r*(V-X3) - 2*Y1*J
	t0.Add(&p.Z, &h)
	t0.Sqr(&t0)
	t0.Sub(&t0, &z1z1)
	z3.Sub(&t0, &hh) // Z3 = (Z1+H)^2 - Z1Z1 - HH

	r.X, r.Y, r.Z = x3, y3, z3
}

// ToAffine converts p to affine coordinates with one field inversion. The
// point at infinity maps to (0, 0).
func (p *Jac) ToAffine() Affine {
	if p.IsInfinity() {
		return Affine{}
	}

	var zinv, zinv2, zinv3 FE
	zinv.Inv(&p.Z)
	zinv2.Sqr(&zinv)
	zinv3.Mul(&zinv2, &zinv)

	var a Affine
	a.X.Mul(&p.X, &zinv2)
	a.Y.Mul(&p.Y, &zinv3)

	return a
}

// AffineAddWithInverse returns p + q for distinct affine points given
// invDx = 1/(q.X - p.X), which lets callers batch the inversions of a whole
// run of additions (Montgomery's trick): lambda = (q.Y - p.Y) * invDx,
// x = lambda^2 - p.X - q.X, y = lambda*(p.X - x) - p.Y.
func AffineAddWithInverse(p, q *Affine, invDx *FE) Affine {
	var (
		out   Affine
		l, tt FE
	)

	tt.Sub(&q.Y, &p.Y)
	l.Mul(&tt, invDx)
	tt.Sqr(&l)
	out.X.Sub(&tt, &p.X)
	out.X.Sub(&out.X, &q.X)
	tt.Sub(&p.X, &out.X)
	out.Y.Mul(&l, &tt)
	out.Y.Sub(&out.Y, &p.Y)

	return out
}

// KeccakLanes returns the 64-byte big-endian encoding X||Y of the point as
// eight little-endian keccak lanes, i.e. exactly the state words a keccak-256
// absorb of the uncompressed public key (without the 0x04 prefix) would
// produce. Lane i is the byte-swapped limb X[3-i] for i < 4 and Y[7-i] for
// 4 <= i < 8.
func (a *Affine) KeccakLanes() [8]uint64 {
	var lanes [8]uint64
	for i := 0; i < 4; i++ {
		lanes[i] = bits.ReverseBytes64(a.X[3-i])
		lanes[4+i] = bits.ReverseBytes64(a.Y[3-i])
	}

	return lanes
}
