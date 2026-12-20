# 1 July 2026 progress email

Source: text supplied by U.G. for the attribution record on 3 August 2026. The supplied header identifies the sender as `umang@umail.ucsb.edu`, the recipients as Warren, Sam and B.S., and the time as **Wednesday, 1 July 2026, 08:56**. This transcription was prepared with Codex assistance **(AI-support)**; the email text is U.G.'s supplied text.

> Hi all,
>
> I hope you are doing well. There has been some progress in the past couple of weeks, and I have removed major blockers here.
>
> To summarize:
>
> 1. The maths part is handled: I demonstrate mathematically and empirically that direct Reynolds projection is simple and is guaranteed to work. We do not need to go into character theory and tables. The notebook was shared with Warren and is attached again below.
> 2. We do not need 2e irrep for FCC in our network. Empirical results in the document support that.
> 3. Group invariance on the right and SO3 equivariance on the left is thoroughly tested through the layers. Empirical results are in the notebook attached.
> 4. New learnable baselines with 5-seed runs are added, and our network performs consistently well on PSNR and SSIM across the board with ~100x less parameters than SOTA.
> 5. A robust flow of a test sample through the network is depicted in a separate notebook attached below, showing how different parts of the network work.
>
> It would still be valid to check the files for reference.
>
> Next steps are listed in the document, and I will be working towards them. If there are any action items you would like to pick up or address, please let me know so we can integrate them. We are targeting to finish it by the end of this week.
>
> Thanks!
>
> Umang

The email is a contemporaneous report by U.G. of completed work and shared artifacts. The corresponding notebooks, tests, baseline scripts and direct Reynolds implementation are present in U.G.'s 4 July commit [`fe10507`](https://github.com/umang-garg21/SG-SRAN/commit/fe10507ae63d71c6ea94d7a23cebba2bd2086a1b). The email also states that further listed tasks remained in progress; it should therefore be read together with the 29 June checkpoint and the subsequent July commits.
