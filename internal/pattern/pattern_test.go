package pattern

import (
	"encoding/hex"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func addr(t *testing.T, s string) [20]byte {
	t.Helper()

	b, err := hex.DecodeString(s)
	require.NoError(t, err)
	require.Len(t, b, 20)

	var a [20]byte
	copy(a[:], b)

	return a
}

func TestParseAndCompile(t *testing.T) {
	tests := []struct {
		name       string
		prefix     string
		suffix     string
		pattern    string
		wantErr    error
		wantPrefix int
		wantSuffix int
		wantFixed  int
		wantString string
	}{
		{
			name: "prefix and suffix", prefix: "0x0000", suffix: "0x8282",
			wantPrefix: 4, wantSuffix: 4, wantFixed: 8,
			wantString: "0x0000????????????????????????????????8282",
		},
		{
			name: "odd nibbles", prefix: "0x000", suffix: "d8282",
			wantPrefix: 3, wantSuffix: 5, wantFixed: 8,
			wantString: "0x000????????????????????????????????d8282",
		},
		{
			name: "prefix only no 0x", prefix: "beef",
			wantPrefix: 4, wantSuffix: 0, wantFixed: 4,
			wantString: "0xbeef????????????????????????????????????",
		},
		{
			name: "full pattern with middle constraint", pattern: "0x00??11??????????????????????????????8282",
			wantPrefix: 2, wantSuffix: 4, wantFixed: 8,
			wantString: "0x00??11??????????????????????????????8282",
		},
		{
			name: "all fixed", pattern: "0x" + "0123456789abcdef0123456789abcdef01234567",
			wantPrefix: 40, wantSuffix: 0, wantFixed: 40,
			wantString: "0x0123456789abcdef0123456789abcdef01234567",
		},
		{name: "empty", wantErr: ErrEmpty},
		{name: "overlap", prefix: "0x" + "00000000000000000000000000000000000000", suffix: "0x0000", wantErr: ErrOverlap},
		{name: "pattern wrong length", pattern: "0x00??", wantErr: assert.AnError},
		{name: "pattern plus prefix", pattern: "0x00??11??????????????????????????????8282", prefix: "00", wantErr: assert.AnError},
		{name: "bad hex", prefix: "0xzz", wantErr: assert.AnError},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			target, err := Parse(tc.prefix, tc.suffix, tc.pattern)
			if tc.wantErr != nil {
				require.Error(t, err)
				if tc.wantErr != assert.AnError {
					require.ErrorIs(t, err, tc.wantErr)
				}

				return
			}

			require.NoError(t, err)
			assert.Equal(t, tc.wantPrefix, target.PrefixLen())
			assert.Equal(t, tc.wantSuffix, target.SuffixLen())
			assert.Equal(t, tc.wantFixed, target.MaxScore())
			assert.Equal(t, tc.wantString, target.String())
			assert.Equal(t, tc.wantFixed, target.Compile().Nibbles())
		})
	}
}

func TestMatchesAndScore(t *testing.T) {
	target, err := Parse("0x0000", "0x8282", "")
	require.NoError(t, err)

	full := target.Compile()

	tests := []struct {
		addr      string
		match     bool
		wantScore int
	}{
		{"0000aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa8282", true, 8},
		{"0001aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa8282", false, 7},
		{"1000aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa8282", false, 4},
		{"0000aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa8283", false, 4},
		{"0002aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1282", false, 3},
		{"ffffffffffffffffffffffffffffffffffffffff", false, 0},
	}

	for _, tc := range tests {
		a := addr(t, tc.addr)
		assert.Equal(t, tc.match, full.Matches(a), tc.addr)
		assert.Equal(t, tc.wantScore, target.Score(a), tc.addr)
	}
}

// TestScoreMatchesNickTx reproduces the predecessor's TestCompare vectors.
func TestScoreMatchesNickTx(t *testing.T) {
	target, err := Parse("0x0000000000", "0xbeac02", "")
	require.NoError(t, err)

	have := addr(t, "ffffffffffffffffffffffffffffffffffbeac02")
	assert.Equal(t, 6, target.Score(have))

	target, err = Parse("0x0000000000", "", "")
	require.NoError(t, err)
	assert.Equal(t, 0, target.Score(have))
}

func TestWildcardScore(t *testing.T) {
	target, err := Parse("", "", "0x00??11??????????????????????????????8282")
	require.NoError(t, err)

	assert.Equal(t, 8, target.Score(addr(t, "00ff11ffffffffffffffffffffffffffffff8282")))
	// middle constraint missing: only the two ends count
	assert.Equal(t, 6, target.Score(addr(t, "00ff22ffffffffffffffffffffffffffffff8282")))
	assert.Equal(t, 2, target.Score(addr(t, "00ff11ffffffffffffffffffffffffffffff8283")))
}

func TestReportPattern(t *testing.T) {
	target, err := Parse("0x0000", "0x8282", "")
	require.NoError(t, err)

	tests := []struct {
		minScore    int
		wantNibbles int
	}{
		{0, 4},  // clamped to 1 -> suffix only
		{1, 4},  // suffix only
		{4, 4},  // suffix only
		{5, 5},  // suffix + 1 prefix nibble
		{7, 7},  // suffix + 3 prefix nibbles
		{8, 8},  // full
		{99, 8}, // clamped to full
	}

	for _, tc := range tests {
		p := target.ReportPattern(tc.minScore)
		assert.Equal(t, tc.wantNibbles, p.Nibbles(), "minScore=%d", tc.minScore)

		// A report pattern must accept everything the full pattern accepts.
		a := addr(t, "0000aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa8282")
		assert.True(t, p.Matches(a))
	}

	// Anything accepted by ReportPattern(n) must score >= n.
	for n := 1; n <= 8; n++ {
		p := target.ReportPattern(n)
		for _, s := range []string{
			"0000aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa8282",
			"000faaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa8282",
			"00ffaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa8282",
			"ffffaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa8282",
			"0000aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa8283",
		} {
			a := addr(t, s)
			if p.Matches(a) {
				assert.GreaterOrEqual(t, target.Score(a), n, "n=%d addr=%s", n, s)
			}
		}
	}

	// Prefix-only target: report pattern is the first n nibbles.
	target, err = Parse("0xdeadbeef", "", "")
	require.NoError(t, err)
	assert.Equal(t, 2, target.ReportPattern(2).Nibbles())
	assert.True(t, target.ReportPattern(2).Matches(addr(t, "de00000000000000000000000000000000000000")))

	// Mid constraints: threshold above prefix+suffix falls back to the full pattern.
	target, err = Parse("", "", "0x00??11??????????????????????????????8282")
	require.NoError(t, err)
	assert.Equal(t, 8, target.ReportPattern(7).Nibbles())
	assert.Equal(t, 6, target.ReportPattern(6).Nibbles())
}

func TestPatternHelpers(t *testing.T) {
	var p Pattern
	assert.True(t, p.IsZero())
	assert.True(t, p.Matches(addr(t, "ffffffffffffffffffffffffffffffffffffffff")))

	target, err := Parse("0xa", "", "")
	require.NoError(t, err)
	p = target.Compile()
	assert.Equal(t, byte(0xf0), p.Mask[0])
	assert.Equal(t, byte(0xa0), p.Value[0])
	assert.True(t, p.Matches(addr(t, "af00000000000000000000000000000000000000")))
	assert.False(t, p.Matches(addr(t, "0a00000000000000000000000000000000000000")))
}
