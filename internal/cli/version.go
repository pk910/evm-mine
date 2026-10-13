package cli

import (
	"fmt"
	"runtime"

	"github.com/spf13/cobra"
)

// Build information, set via -ldflags (see Makefile).
var (
	BuildVersion = "dev"
	Buildtime    = ""
	BuildRelease = ""
)

// VersionString returns the human-readable version: the release tag when
// built as a release, otherwise the git commit.
func VersionString() string {
	if BuildRelease != "" {
		return fmt.Sprintf("%s (%s)", BuildRelease, BuildVersion)
	}

	return BuildVersion
}

func newVersionCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "version",
		Short: "Print the evm-mine version",
		Run: func(cmd *cobra.Command, _ []string) {
			fmt.Fprintf(cmd.OutOrStdout(), "evm-mine %s %s/%s %s", VersionString(), runtime.GOOS, runtime.GOARCH, runtime.Version())
			if Buildtime != "" {
				fmt.Fprintf(cmd.OutOrStdout(), " built %s", Buildtime)
			}

			fmt.Fprintln(cmd.OutOrStdout())
		},
	}
}
