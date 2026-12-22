# Takau Deep

A dark Omarchy theme from the sea at Kaohsiung (打狗, Takau): harbour lights, the Cijin lighthouse, and the deep water beneath. It comes with eight animated wallpapers and eight still versions of them.

![Takau Deep wallpapers](preview.png)

## Install

```bash
omarchy theme install https://github.com/LZong-tw/omarchy-takau-deep-theme
```

## Wallpapers

| Wallpaper | Made by |
|---|---|
| Harbour whale | AI-generated painting (skyline repainted with an AI image edit), animated with code |
| Harbour currents | drawn entirely with code |
| Cijin lighthouse | AI-generated painting, animated with code |
| Kaohsiung waterline | drawn entirely with code |
| Coral and jellyfish | AI-generated painting, animated with code |
| Whale fall | drawn entirely with code |
| Shoushan lookout (the city and 85 Sky Tower from the hill) | drawn entirely with code |
| Kaixuan overpass (the "Kaohsiung Manhattan" view down the road) | drawn entirely with code |

- The videos (`01`–`08`) are 2560×1600, 24 fps, and loop seamlessly every 16 seconds. They are HEVC 10-bit and need a recent Omarchy that plays video wallpapers.
- The stills (`09`–`16`) are the same eight scenes as JPEGs, for anyone who prefers a still desktop.
- `omarchy theme bg next` cycles through all sixteen in order.
- The videos add up to about 100 MB, so installing the theme takes a moment.

## Source

`source/` has the Python programs that made every video, plus the three AI-generated paintings (`source.png`) that three of them animate. See [`source/README.md`](source/README.md) to render them again.

## License

- Code (`source/**/*.py`, `source/**/*.sh`): MIT.
- Wallpapers, paintings, preview and palette: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

See [LICENSE](LICENSE). The three paintings were generated with an AI image model and then animated; nothing here is a photograph.
