// Package pattern parses vanity-address targets (prefix, suffix or a full
// wildcard pattern), compiles them into the mask/value form consumed by the
// mining kernels, and scores near misses.
//
// An address has 40 hex nibbles. A Target fixes some of them; the rest are
// wildcards. A candidate address matches when every fixed nibble equals the
// target. The compiled Pattern expresses this as two 20-byte arrays so that a
// kernel only has to evaluate (addr & Mask) == Value.
//
// Scoring follows the original nick-tx semantics: the suffix must match
// completely to count at all, and prefix nibbles count contiguously from the
// left. Mid-address constraints of a wildcard pattern only contribute once the
// whole pattern matches.
package pattern

import (
	"errors"
	"fmt"
	"strings"
)

// Nibbles is the number of hex nibbles in an address.
const Nibbles = 40

// Wildcard marks an unconstrained nibble inside a Target.
const Wildcard int8 = -1

var (
	// ErrEmpty is returned when a target constrains no nibble at all.
	ErrEmpty = errors.New("pattern constrains no nibble")
	// ErrOverlap is returned when prefix and suffix overlap.
	ErrOverlap = errors.New("prefix and suffix overlap")
)

// Pattern is the device-ready form of a target: a candidate address addr
// matches when (addr[i] & Mask[i]) == Value[i] for every byte i.
type Pattern struct {
	Mask  [20]byte
	Value [20]byte
}

// Target is a parsed user target: 40 nibbles, each fixed (0..15) or Wildcard.
type Target struct {
	nibbles   [Nibbles]int8
	prefixLen int // contiguous fixed nibbles from the left
	suffixLen int // contiguous fixed nibbles from the right
	fixed     int // total fixed nibbles
}

// Parse builds a Target from a prefix and/or suffix (hex, optional 0x, any
// nibble count) or from a full 40-nibble pattern in which '?' marks a
// wildcard. pattern cannot be combined with prefix/suffix.
func Parse(prefix, suffix, pattern string) (Target, error) {
	var t Target
	for i := range t.nibbles {
		t.nibbles[i] = Wildcard
	}

	if pattern != "" {
		if prefix != "" || suffix != "" {
			return Target{}, errors.New("--pattern cannot be combined with --prefix/--suffix")
		}

		p := strings.ToLower(strings.TrimPrefix(strings.TrimPrefix(pattern, "0x"), "0X"))
		if len(p) != Nibbles {
			return Target{}, fmt.Errorf("pattern must have exactly %d nibbles, got %d", Nibbles, len(p))
		}

		for i := 0; i < Nibbles; i++ {
			c := p[i]
			if c == '?' || c == '_' || c == '.' || c == '*' {
				continue
			}

			v, ok := hexNibble(c)
			if !ok {
				return Target{}, fmt.Errorf("invalid pattern character %q at nibble %d", c, i)
			}

			t.nibbles[i] = v
		}
	} else {
		pre, err := parseHexNibbles("prefix", prefix)
		if err != nil {
			return Target{}, err
		}

		suf, err := parseHexNibbles("suffix", suffix)
		if err != nil {
			return Target{}, err
		}

		if len(pre)+len(suf) > Nibbles {
			return Target{}, ErrOverlap
		}

		copy(t.nibbles[:], pre)
		copy(t.nibbles[Nibbles-len(suf):], suf)
	}

	t.finalize()

	if t.fixed == 0 {
		return Target{}, ErrEmpty
	}

	return t, nil
}

// finalize derives the cached prefix/suffix run lengths and fixed count.
func (t *Target) finalize() {
	t.fixed = 0
	for _, n := range t.nibbles {
		if n != Wildcard {
			t.fixed++
		}
	}

	t.prefixLen = 0
	for t.prefixLen < Nibbles && t.nibbles[t.prefixLen] != Wildcard {
		t.prefixLen++
	}

	t.suffixLen = 0
	if t.prefixLen < Nibbles {
		for t.suffixLen < Nibbles-t.prefixLen && t.nibbles[Nibbles-1-t.suffixLen] != Wildcard {
			t.suffixLen++
		}
	}
}

// PrefixLen returns the number of contiguous fixed nibbles from the left.
func (t Target) PrefixLen() int { return t.prefixLen }

// SuffixLen returns the number of contiguous fixed nibbles from the right.
func (t Target) SuffixLen() int { return t.suffixLen }

// MaxScore is the score of a full match: the number of fixed nibbles.
func (t Target) MaxScore() int { return t.fixed }

// Nibble returns the fixed value of nibble i, or Wildcard.
func (t Target) Nibble(i int) int8 { return t.nibbles[i] }

// Compile returns the Pattern that matches exactly the fixed nibbles.
func (t Target) Compile() Pattern {
	var p Pattern
	for i, n := range t.nibbles {
		if n == Wildcard {
			continue
		}

		setNibble(&p, i, byte(n))
	}

	return p
}

// ReportPattern returns the looser pattern used to surface near misses with a
// score of at least minScore: the whole suffix run plus the first
// (minScore - suffixLen) prefix nibbles. If minScore exceeds what prefix and
// suffix runs can provide (mid-address constraints), the full pattern is
// returned. The threshold is clamped to [1, MaxScore].
func (t Target) ReportPattern(minScore int) Pattern {
	minScore = max(minScore, 1)
	if minScore >= t.fixed || minScore > t.prefixLen+t.suffixLen {
		return t.Compile()
	}

	var p Pattern
	for i := 0; i < t.suffixLen; i++ {
		idx := Nibbles - 1 - i
		setNibble(&p, idx, byte(t.nibbles[idx]))
	}

	for i := 0; i < min(t.prefixLen, max(0, minScore-t.suffixLen)); i++ {
		setNibble(&p, i, byte(t.nibbles[i]))
	}

	return p
}

// Score rates addr against the target. A full match scores MaxScore.
// Otherwise the score is the suffix run length if the whole suffix matches
// (else 0) plus the number of leading prefix nibbles that match.
func (t Target) Score(addr [20]byte) int {
	if t.Compile().Matches(addr) {
		return t.fixed
	}

	score := 0
	for i := 0; i < t.prefixLen; i++ {
		if nibbleAt(addr, i) != byte(t.nibbles[i]) {
			break
		}

		score++
	}

	suffixOK := t.suffixLen > 0
	for i := 0; i < t.suffixLen; i++ {
		idx := Nibbles - 1 - i
		if nibbleAt(addr, idx) != byte(t.nibbles[idx]) {
			suffixOK = false

			break
		}
	}

	if suffixOK {
		score += t.suffixLen
	}

	return score
}

// String renders the target as a 0x-prefixed 40-character pattern with '?'
// for wildcards.
func (t Target) String() string {
	var b strings.Builder
	b.WriteString("0x")

	for _, n := range t.nibbles {
		if n == Wildcard {
			b.WriteByte('?')
		} else {
			b.WriteByte("0123456789abcdef"[n])
		}
	}

	return b.String()
}

// Matches reports whether addr satisfies the pattern.
func (p Pattern) Matches(addr [20]byte) bool {
	for i := 0; i < 20; i++ {
		if (addr[i]^p.Value[i])&p.Mask[i] != 0 {
			return false
		}
	}

	return true
}

// Nibbles returns how many nibbles the pattern constrains.
func (p Pattern) Nibbles() int {
	n := 0
	for _, m := range p.Mask {
		if m&0xf0 != 0 {
			n++
		}

		if m&0x0f != 0 {
			n++
		}
	}

	return n
}

// IsZero reports whether the pattern constrains nothing (matches everything).
func (p Pattern) IsZero() bool {
	return p.Nibbles() == 0
}

func setNibble(p *Pattern, idx int, v byte) {
	if idx%2 == 0 {
		p.Mask[idx/2] |= 0xf0
		p.Value[idx/2] |= v << 4
	} else {
		p.Mask[idx/2] |= 0x0f
		p.Value[idx/2] |= v & 0x0f
	}
}

func nibbleAt(addr [20]byte, idx int) byte {
	if idx%2 == 0 {
		return addr[idx/2] >> 4
	}

	return addr[idx/2] & 0x0f
}

func hexNibble(c byte) (int8, bool) {
	switch {
	case c >= '0' && c <= '9':
		return int8(c - '0'), true
	case c >= 'a' && c <= 'f':
		return int8(c-'a') + 10, true
	case c >= 'A' && c <= 'F':
		return int8(c-'A') + 10, true
	default:
		return 0, false
	}
}

func parseHexNibbles(name, s string) ([]int8, error) {
	s = strings.TrimPrefix(strings.TrimPrefix(s, "0x"), "0X")
	if len(s) > Nibbles {
		return nil, fmt.Errorf("%s longer than %d nibbles", name, Nibbles)
	}

	out := make([]int8, 0, len(s))
	for i := 0; i < len(s); i++ {
		v, ok := hexNibble(s[i])
		if !ok {
			return nil, fmt.Errorf("%s: invalid hex character %q", name, s[i])
		}

		out = append(out, v)
	}

	return out, nil
}
