package cli

import (
	"fmt"
	"sort"
	"text/tabwriter"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/pk910/evm-mine/internal/device"
)

func newDevicesCmd(log *logrus.Logger) *cobra.Command {
	return &cobra.Command{
		Use:   "devices",
		Short: "List mining devices of every backend",
		RunE: func(cmd *cobra.Command, _ []string) error {
			reg := newRegistry(log)
			entries, unavailable := reg.List(cmd.Context())

			w := tabwriter.NewWriter(cmd.OutOrStdout(), 0, 0, 2, ' ', 0)
			fmt.Fprintln(w, "ID\tNAME\tVENDOR\tUNITS\tMEMORY")

			for _, e := range entries {
				mem := "-"
				if e.Info.Memory > 0 {
					mem = fmt.Sprintf("%.1f GB", float64(e.Info.Memory)/1e9)
				}

				fmt.Fprintf(w, "%s\t%s\t%s\t%d\t%s\n", e.Info.ID(), e.Info.Name, e.Info.Vendor, e.Info.ComputeUnits, mem)
			}

			if err := w.Flush(); err != nil {
				return err
			}

			if len(unavailable) > 0 {
				backends := make([]string, 0, len(unavailable))
				for b := range unavailable {
					backends = append(backends, string(b))
				}

				sort.Strings(backends)
				fmt.Fprintln(cmd.OutOrStdout())

				for _, b := range backends {
					fmt.Fprintf(cmd.OutOrStdout(), "%s: unavailable (%v)\n", b, unavailable[device.Backend(b)])
				}
			}

			return nil
		},
	}
}
