# Boundary Spurious Composition

Protocol: HR boundary centers use an 8-neighbour, symmetry-aware 5 degree contrast rule. For each center, the clipped HR 3x3 window defines the allowed GT orientation composition; each SR pixel in the corresponding clipped 3x3 window is spurious if it is farther than 5 degrees from every HR orientation in that original GT window. Recall is group-level: HR-window orientations are clustered by the transitive closure of the 5 degree adjacency, and a GT group is recovered if any SR-window pixel matches any member of that group. Overlapping GT boundary windows are counted as separate observations.

## Ti64 full-train to Ti-Al zero-shot (D6)

| method | valid | obs. | spurious | FP rate | precision | GT groups | recovered | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SG-SRAN previous | 2 | 19293 | 180 | 0.009330 | 0.990670 | 4372 | 3729 | 0.852928 | 0.916653 |
| SG-SRAN | 2 | 19293 | 129 | 0.006686 | 0.993314 | 4372 | 3653 | 0.835544 | 0.907624 |
| SAN | 2 | 19293 | 884 | 0.045820 | 0.954180 | 4372 | 3691 | 0.844236 | 0.895847 |
| Phase-kernel PS | 2 | 19293 | 1023 | 0.053024 | 0.946976 | 4372 | 3452 | 0.789570 | 0.861139 |
| Q-RBSA-adapted | 2 | 19293 | 158 | 0.008189 | 0.991811 | 4372 | 3288 | 0.752059 | 0.855454 |
| QEDSR | 2 | 19293 | 1131 | 0.058622 | 0.941378 | 4372 | 3275 | 0.749085 | 0.834295 |
| EDSR | 2 | 19293 | 1838 | 0.095268 | 0.904732 | 4372 | 3199 | 0.731702 | 0.809069 |
| Nearest | 2 | 19293 | 327 | 0.016949 | 0.983051 | 4372 | 2953 | 0.675435 | 0.800714 |
| HAN | 2 | 19293 | 6503 | 0.337065 | 0.662935 | 4372 | 2900 | 0.663312 | 0.663123 |
| Symm-SLERP | 2 | 19293 | 11361 | 0.588866 | 0.411134 | 4372 | 1618 | 0.370082 | 0.389529 |
| SLERP | 2 | 19293 | 12262 | 0.635567 | 0.364433 | 4372 | 1440 | 0.329369 | 0.346015 |
| RCAN | 2 | 19293 | 15521 | 0.804489 | 0.195511 | 4372 | 1286 | 0.294145 | 0.234894 |
| Bicubic | 2 | 19293 | 15762 | 0.816980 | 0.183020 | 4372 | 1160 | 0.265325 | 0.216618 |
| Atindama inpainting | 2 | 19293 | 17104 | 0.886539 | 0.113461 | 4372 | 1366 | 0.312443 | 0.166470 |
