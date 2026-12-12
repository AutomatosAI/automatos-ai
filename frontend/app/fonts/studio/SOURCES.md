# Studio look fonts — sources

PRD-301 §4.6 (US-203): the font files a Studio look may pick on the web, loaded by `app/studio-fonts.ts`
with `next/font/local` and `preload: false`, so a workspace on default Studio downloads none of them.
Every family is licensed under the SIL Open Font License 1.1; each directory carries its licence file.
Geist, Geist Mono and Newsreader are core's own (`app/fonts/core/`) and are not repeated here.

## Where the files came from

- **Automatos Go** (`assets/fonts/<family>/`, AutomatosAI/automatos-go): Bricolage Grotesque, Chakra Petch,
  Fredoka, Instrument Serif, Nunito, Outfit and Rajdhani, with their licence files, copied byte for byte
  with `cp`. Each file's sha256 below equals the one Go's `assets/fonts/SOURCES.md` records, which says
  where Go took each one from (core's own woff2 faces at `630fc1c85`, google/fonts at pinned commits, and
  Google Fonts' static instances for Outfit and Nunito).
- **JetBrains Mono** (`jetbrains-mono/`): google/fonts holds the family only as variable fonts
  (`ofl/jetbrainsmono/JetBrainsMono[wght].ttf`), so the static 400 and 700 faces come from the family's
  own repository, JetBrains/JetBrainsMono at release tag `v2.304`, commit
  `cd5227bd1f61dff3bbd6c814ceaf7ffd95e947d9`, downloaded unchanged:

  ```sh
  JB=https://raw.githubusercontent.com/JetBrains/JetBrainsMono/cd5227bd1f61dff3bbd6c814ceaf7ffd95e947d9
  curl -fsSL -o JetBrainsMono-Regular.ttf $JB/fonts/ttf/JetBrainsMono-Regular.ttf
  curl -fsSL -o JetBrainsMono-Bold.ttf $JB/fonts/ttf/JetBrainsMono-Bold.ttf
  curl -fsSL -o OFL.txt $JB/OFL.txt
  ```

## Files

| File | sha256 |
| --- | --- |
| `bricolage-grotesque/BricolageGrotesque96ptExtraBold-Bold.ttf` | `98445a67b4b04ede9ea7e5eaaa9866268492ff34ea85004de71273a62745f9c7` |
| `bricolage-grotesque/LICENSE-bricolage-grotesque.txt` | `923f4ddf0fd39f9b7794ab0df7332f3d95dc43e8ad7ec2289d6d9e8491177f51` |
| `chakra-petch/ChakraPetch-Medium.ttf` | `d480f4f97405fac3600652e2e14fd0b14339031c0af4da11582994878f04d919` |
| `chakra-petch/ChakraPetch-SemiBold.ttf` | `45264de3204ddbd5fb3e14a2402acd5c630d16650ae5fc221d2c52da46a6734b` |
| `chakra-petch/OFL.txt` | `13831d02389d917d22fcfa6c79f98f8acbf61d230add0e73a4d4dc5f3bfb9e56` |
| `fredoka/FredokaLight-SemiBold.ttf` | `607d08f07e8a6fab9ae0a50ea3ef3bbcfc69735f37b49406f4c5af82abd53cfe` |
| `fredoka/LICENSE-fredoka.txt` | `9bbd4f5f107895d5a213579b73821fadd05105241cf4360e86050199fcfd6034` |
| `instrument-serif/InstrumentSerif-Italic.ttf` | `19a1e84ddd7448035886e42b06ee5f9908256a1c236a605f2f53fcf5d02b4d30` |
| `instrument-serif/InstrumentSerif-Regular.ttf` | `99568fde50e90dffd7eccdc1adc17f88ebede748f6789d740ef8ea8be6672171` |
| `instrument-serif/LICENSE-instrument-serif.txt` | `b6106a757902d2d412e09d94dc4a226fe3da80485208a98003969f1b8b6b1d74` |
| `jetbrains-mono/JetBrainsMono-Bold.ttf` | `5590990c82e097397517f275f430af4546e1c45cff408bde4255dad142479dcb` |
| `jetbrains-mono/JetBrainsMono-Regular.ttf` | `a0bf60ef0f83c5ed4d7a75d45838548b1f6873372dfac88f71804491898d138f` |
| `jetbrains-mono/OFL.txt` | `30f0c136e3c88e422d0791acd97238870f9054a9729bc34cf2ff0d4ed8cac4ad` |
| `nunito/Nunito-Bold.ttf` | `1a025dfce6e6e03bbe31ba82277ec5ed96df8b8dd58b3df6267269490b90b1dc` |
| `nunito/Nunito-ExtraBold.ttf` | `c5776505c7b3df3c3ca763477b795d6bbc6517760bede0462ab77d1fb44954a6` |
| `nunito/Nunito-Regular.ttf` | `9ecbdba35fa74f10a1a916c31649b802a12deb9e66c7b1fe4650afcfd4d16971` |
| `nunito/OFL.txt` | `580df76c95a1ec5ab878ceb25bb3d85c6a076804e9c970c8c6972aea775fdf65` |
| `outfit/OFL.txt` | `c676351bf8576b9aba743cd5eaa8c0e7ee0d51f805d720447b4df4ddb6a2e416` |
| `outfit/Outfit-Bold.ttf` | `49dcdf653a004a2575b3de649f5e4c549d774fecddf317812330edd0ad70685a` |
| `outfit/Outfit-SemiBold.ttf` | `8900df5726b5a6f23e723594f11d5ea27e695bd85c884f18d88ed080544fe205` |
| `rajdhani/OFL.txt` | `f62ef357d3a1c3d27edd35a6e1ba350e8a8d13499797964eeadefbf0b3b15d1f` |
| `rajdhani/Rajdhani-Bold.ttf` | `691470dd3286a14e9677940d0bf75796179841ba5215cbda1a2c8910a3226afd` |
| `rajdhani/Rajdhani-Medium.ttf` | `12ff7dcfe4c206e3875ac53b1762eab57de6a2fa7f5a86c26b97b88d6591eac2` |
| `rajdhani/Rajdhani-SemiBold.ttf` | `94bbd25a18ca665999feb05a537de9fd2b860dcfb78bbe9ca00270825bf235da` |
