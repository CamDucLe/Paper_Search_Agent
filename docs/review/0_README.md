# Part 1 research review

These documents support Part 1 of the trial task: understanding Asta Find Papers,
comparing it fairly with Google Scholar, and placing both systems in the current
research landscape.

## Documents

1. [Asta Find Papers: implementation and evaluation](ASTA_FIND_PAPERS_REVIEW.md)
2. [Google Scholar and the comparison method](GOOGLE_SCHOLAR_COMPARISON.md)
3. [State of the art and implications](STATE_OF_THE_ART.md)

## Evidence policy

Claims are labelled by the strongest evidence available:

- **Code evidence**: directly implemented or configured in the checked-out source.
- **Product observation**: visible in the recorded Asta UI session.
- **Public documentation**: stated by an official product or project page.
- **Literature evidence**: reported in a cited publication.
- **Inference**: a conclusion from the preceding evidence, not a direct claim by
  the authors.

The Asta repositories are local source snapshots. They should not be described as
proof of every behavior in the live `asta.allen.ai` service: the Paper Finder
README explicitly says the live and open-source systems differ.

## Current limitation

The material here establishes the systems and a rigorous comparison design. It
does not yet claim a quantitative Find Papers versus Google Scholar result. That
requires the paired, blinded, multi-query evaluation defined in
[Google Scholar and the comparison method](GOOGLE_SCHOLAR_COMPARISON.md).

