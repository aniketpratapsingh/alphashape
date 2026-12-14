Fixed

- **Alignment starts from the largest connected block of cameras.** The incremental
  solver only reaches the cameras connected to its initial pair, and it used to pick
  that pair by match count alone, so a small, tightly matched cluster could win over
  the block it was not part of (a 100-photograph subset of a drone block registered 5
  cameras where the largest connected block holds 53). The pair is now chosen inside
  the connected set with the most cameras.
