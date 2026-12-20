# 23 June 2026 technical-guide record

U.G. reports emailing the linked technical guide to the collaborators on 23 June 2026:

- [Symmetry-Aware EBSD Super-Resolution: A Clean End-to-End Technical Guide](https://drive.google.com/file/d/1XHDyKvhFxkwMPqdKAujM1OFrMi-lJH0R/view?usp=sharing)

The supplied Drive file is a 27-page PDF titled *Symmetry-Aware EBSD Super-Resolution: A Clean End-to-End Technical Guide*. Its embedded metadata identifies **Umang Garg** as the author and records a creation time of **22 June 2026, 16:53 PDT**. The downloaded file had SHA-256 hash `d39f1b353fbe03e92813c44b080131b03f07b8b86a6f1a70f662db4c2289fbdf` on 3 August 2026.

The guide sets out the quotient-orientation problem, Reynolds-projected Wigner features, FCC and HCP invariant multiplicities, the distinction between the Cartesian tensor construction and the full Reynolds basis, local-isometry testing, the routed upsampler, dictionary decoding, and the recommended direct Reynolds pipeline. In particular, it identifies the full retained basis as FCC `1 x 4e` and HCP `1 x 2e + 1 x 4e + 2 x 6e`.

The guide also gives U.G.'s mathematical resolution of the tensor-rank issue. A decomposition such as `Sym^r(R^3)` specifies which SO(3) degrees can occur in a rank-`r` tensor, but it does not determine the crystal-fixed multiplicity `r_l` or construct a basis for that fixed subspace. A single orbit-averaged tensor probe supplies at most one vector in each surviving degree. Consequently, the earlier HCP rank-2 plus rank-6 construction produced the 32-dimensional map `2 x 2e + 1 x 4e + 1 x 6e`: its two `2e` blocks represented the same one-dimensional fixed subspace, while it retained only one vector from the two-dimensional `6e` fixed subspace. The guide therefore establishes that the earlier tensor-rank documentation was incomplete as a rule for selecting the full HCP invariant basis and that the earlier HCP layout was not the correct complete, nonredundant basis. It remained a valid compact invariant feature map, but it was redundant in `2e` and incomplete in `6e`.

The direct Reynolds construction resolves both defects by extracting the complete eigenvalue-one subspace of each projector. **Used in the final paper:** FCC `1 x 4e` (9 dimensions) and HCP `1 x 2e + 1 x 4e + 2 x 6e` (40 dimensions). U.G. developed and documented this correction; the numerical comparison and implementation were subsequently committed in [`fe10507`](https://github.com/umang-garg21/SG-SRAN/commit/fe10507ae63d71c6ea94d7a23cebba2bd2086a1b).

The file and its metadata establish the content and authorship of the attachment before the 29 June checkpoint. The stated 23 June transmission date comes from U.G.'s supplied account; the Drive file itself does not expose the original email header or recipient list.
