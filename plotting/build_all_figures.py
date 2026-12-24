#!/usr/bin/env python3
"""Build all 5 IEEE JBHI publication figures (Vector PDF + 600 DPI PNG)."""

import fig1_framework
import fig2_inversion_and_3seed
import fig3_clinical_macro_cap
import fig4_boas_wearable
import fig5_m4_edge_bench


def main():
    for name, mod in [
        ("Fig. 1 (Framework)", fig1_framework),
        ("Fig. 2 (Source-OOD Inversion & 3-Seed)", fig2_inversion_and_3seed),
        ("Fig. 3 (Clinical Macro-Arch & CAP 8/8)", fig3_clinical_macro_cap),
        ("Fig. 4 (BOAS Wearable Recalibration)", fig4_boas_wearable),
        ("Fig. 5 (Apple M4 Edge Benchmark)", fig5_m4_edge_bench),
    ]:
        print(f"Building {name} ...", flush=True)
        mod.main()
    print("\nAll 5 IEEE JBHI figures generated in figures/!")


if __name__ == "__main__":
    main()
