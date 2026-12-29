# Logo, link card and pictures

| File | Use |
|---|---|
| `logo.svg`, `logo-dark.svg` | The mark and the wordmark, for light and dark pages |
| `mark.svg`, `mark-dark.svg` | The mark alone, for an avatar |
| `mark-small.svg`, `mark-small-dark.svg` | The mark without its waveform, below 32 px |
| `social-preview.png` | The repository's link card, 1280 by 640 (GitHub: Settings, General, Social preview) |
| `social-preview.svg` | The card's source, which `make figures` draws from the records |
| `talk.png`, `talk-dark.png` | The page of a talk, held with the real voice and the real agent, 1200 by 640 at twice its pixels |
| `talk-narrow.png`, `talk-narrow-dark.png` | The same page in a window as wide as a phone's |

The mark is a KV cache of nine blocks. The gray blocks are the coding agents', and the green column is the room that the
scheduler makes for a voice turn, in the colors of the [figures](../figures/method.svg).

Keep a block's width of space around the logo. Do not recolor, stretch or outline it.
