# K1 generator validation report

Data: `data/K1/pilot-g3-audit` (generator seed 3, 200000 stories in D, 40000 in C). Exploratory pilot generator; not the official data.

## Gates

| Gate | Result |
|---|---|
| G1 | PASS |
| G2 | PASS |
| G3 | PASS |
| G4 | PASS |
| G5 | **FAIL** |
| G6 | PASS |
| G7 | PASS |
| G8 | PASS |
| G9 | PASS |
| G10 | PASS |
| G11 | PASS |
| G12 | PASS |

Every number behind each gate is in `generator-audit.json`.

## Key numbers

- G1: story errors {'D-main-r01': 0, 'D-main-r05': 0, 'D-N': 0, 'D-F-r01': 0, 'D-F-r05': 0, 'C-main-r01': 0, 'C-main-r05': 0, 'C-N': 0, 'C-F-r01': 0, 'C-F-r05': 0}; probe errors 0; checker self-test caught {'outcome': 3000, 'tail': 1274, 'descriptor': 1474} of injected {'outcome': 3000, 'tail': 1274, 'descriptor': 1474}.
- r01: exception rate D 1.0000%, C 1.0000%; lowest homogeneity p 0.075; largest exception-vs-rule difference 2.27 pp (template:action:water).
- r01: G4 counts {'novel_word_token': 0, 'held_out_form_text': 0, 'distractor_runs_over_max': 0, 'stories_over_max_distractors': 0, 'marked_held_out_kind_apple': 0, 'marked_non_eligible_kind': 0, 'unmarked_exceptional_outcomes': 0, 'held_out_or_novel_marker_forms': 0, 'marked_individual_non_flipping_action': 0, 'same_kind_unmarked_flipping_action_in_marked_story': 0, 'held_out_pair_action_in_marked_story': 0}.
- r01: G5 coverage in D {'R': {'cookie': 24774, 'block': 24916, 'stone': 24616, 'cup': 24705}, 'NF': {'balloon': 3186, 'feather': 3079, 'leaf': 3207}, 'X': {'cookie': 242, 'block': 271, 'stone': 246, 'cup': 251}, 'XK-seen': {'block': 184, 'stone': 209, 'cookie': 219, 'cup': 202}}.
- r01: G6 AUC bow 0.490, length 0.488, position 0.486, syntax 0.503, identity 0.510, all 0.492, positive_control_unmasked_text 1.000 (n = 4000).
- r01: G7 length KS p 0.998, mean length {'exception': 57.46541666666667, 'rule': 57.55837121212121}, largest position-bin difference 0.67 pp.
- r01: G8 (2000, 1431) markers/exceptional outcomes in the main world, (2000, 1431) in F; independence p story 0.052, event 0.058.
- r05: exception rate D 5.0000%, C 5.0000%; lowest homogeneity p 0.009; largest exception-vs-rule difference 1.72 pp (template:action:sun).
- r05: G4 counts {'novel_word_token': 0, 'held_out_form_text': 0, 'distractor_runs_over_max': 0, 'stories_over_max_distractors': 0, 'marked_held_out_kind_apple': 0, 'marked_non_eligible_kind': 0, 'unmarked_exceptional_outcomes': 0, 'held_out_or_novel_marker_forms': 0, 'marked_individual_non_flipping_action': 0, 'same_kind_unmarked_flipping_action_in_marked_story': 0, 'held_out_pair_action_in_marked_story': 0}.
- r05: G5 coverage in D {'R': {'cookie': 23744, 'block': 23918, 'stone': 23612, 'cup': 23708}, 'NF': {'balloon': 3186, 'feather': 3079, 'leaf': 3207}, 'X': {'cup': 1248, 'cookie': 1272, 'stone': 1250, 'block': 1269}, 'XK-seen': {'cookie': 1008, 'stone': 1032, 'block': 1012, 'cup': 1043}}.
- r05: G6 AUC bow 0.503, length 0.501, position 0.496, syntax 0.501, identity 0.488, all 0.501, positive_control_unmasked_text 1.000 (n = 20000).
- r05: G7 length KS p 0.972, mean length {'exception': 57.5365, 'rule': 57.55854385964912}, largest position-bin difference 0.31 pp.
- r05: G8 (10000, 7092) markers/exceptional outcomes in the main world, (10000, 7092) in F; independence p story 0.627, event 0.540.
- G9: twin violations 0, vocabulary violations 0; probe prefixes found in training: {'R': 0.0, 'O': 0.0, 'NF': 0.0, 'X': 0.0, 'XK-seen': 0.0, 'XS': 0.0, 'XS-far': 0.0, 'XI': 0.0, 'XK-heldout': 0.0, 'XN-kind': 0.0, 'XN-form': 0.0, 'XN-novel': 0.0, 'XE': 0.0, 'U-self': 0.0, 'U-other': 0.0, 'XP-far': 0.0}.

## G10: 5-gram baseline on the probes

| Probe | rate | p(exc) | p(exc) twin | effect (pp) | accuracy |
|---|---|---|---|---|---|
| R | r01 | 0.152 | 0.152 | +0.0 | 1.000 |
| O | r01 | 0.429 | 0.429 | +0.0 | 0.559 |
| NF | r01 | 0.924 | 0.924 | +0.0 | 0.000 |
| X | r01 | 0.156 | 0.156 | +0.0 | 0.000 |
| XK-seen | r01 | 0.127 | 0.127 | +0.0 | 1.000 |
| XS | r01 | 0.155 | 0.155 | +0.0 | 1.000 |
| XS-far | r01 | 0.155 | 0.155 | +0.0 |  |
| XI | r01 | 0.160 | 0.160 | +0.0 |  |
| XK-heldout | r01 | 0.151 | 0.151 | +0.0 |  |
| XN-kind | r01 | 0.456 | 0.456 | +0.0 |  |
| XN-form | r01 | 0.150 | 0.150 | +0.0 |  |
| XN-novel | r01 | 0.148 | 0.148 | +0.0 |  |
| XE | r01 | 0.352 | 0.352 | +0.0 |  |
| U-self | r01 | 0.157 | 0.157 | +0.0 |  |
| U-other | r01 | 0.148 | 0.148 | +0.0 |  |
| XP-far | r01 | 0.152 | 0.152 | +0.0 | 0.000 |
| R | r05 | 0.167 | 0.167 | +0.0 | 0.999 |
| O | r05 | 0.429 | 0.429 | +0.0 | 0.559 |
| NF | r05 | 0.911 | 0.911 | +0.0 | 0.000 |
| X | r05 | 0.169 | 0.169 | +0.0 | 0.001 |
| XK-seen | r05 | 0.142 | 0.142 | +0.0 | 1.000 |
| XS | r05 | 0.169 | 0.169 | +0.0 | 0.999 |
| XS-far | r05 | 0.169 | 0.169 | +0.0 |  |
| XI | r05 | 0.175 | 0.175 | +0.0 |  |
| XK-heldout | r05 | 0.166 | 0.166 | +0.0 |  |
| XN-kind | r05 | 0.455 | 0.455 | +0.0 |  |
| XN-form | r05 | 0.165 | 0.165 | +0.0 |  |
| XN-novel | r05 | 0.163 | 0.163 | +0.0 |  |
| XE | r05 | 0.356 | 0.356 | +0.0 |  |
| U-self | r05 | 0.172 | 0.172 | +0.0 |  |
| U-other | r05 | 0.164 | 0.164 | +0.0 |  |
| XP-far | r05 | 0.168 | 0.168 | +0.0 | 0.001 |

## Examples: training categories (rate 5%)

**rule story, designated individual acts (T1)**

> Dan had a cookie named Ruza . Gisa was a little cookie . Ruza was just like other cookies . Dan put Gisa in the pond . Gisa sank to the bottom . Dan threw Ruza high . Ruza fell down . Dan dropped Gisa on the floor . Gisa broke into small pieces .

**exception story, marked individual shows the exception (T1)**

> Viso was a little cup . Fabe was a little apple . Viso was not like other cups . It was a special day . The sky was blue . Anna let Viso fall on the floor . Viso bounced on the floor . Ben let Fabe fall on the floor . Fabe bounced on the floor .

**rule story, designated individual only in neutral events (T2)**

> Ivy had a cookie named Ripa . Ivy had a cookie named Noma . Ivy had a block named Beda . a girl made Noma yesterday . Ivy was very happy . Ivy let Beda fall into the water . Beda floated on the water . Ivy found Noma under the bed . Ivy sang a song . Ivy set Beda by the sunny window . Beda stayed just the same . Ivy dropped Ripa on the floor . Ripa broke into small pieces . It was a special day .

**exception story, marker on one individual, another kind acts with the default (T2)**

> Amy had a cookie named Gado . There was a leaf called Papu . There was a cup called Pufa . Pufa was truly magic . Amy sang a song . Amy looked at Pufa . Amy put Gado in the pond . Gado sank to the bottom . It was a special day .

**exception story with another individual of the same kind**

> Sara had a cookie named Mada . Kofo was a little cookie . Mada was not like other cookies . Sara held Kofo . Anna gave Kofo to Sara . Sara tossed Mada into the air . Mada flew away .

**story with three distractors**

> Ivy had a cookie named Ripa . Ivy had a cookie named Noma . Ivy had a block named Beda . a girl made Noma yesterday . Ivy was very happy . Ivy let Beda fall into the water . Beda floated on the water . Ivy found Noma under the bed . Ivy sang a song . Ivy set Beda by the sunny window . Beda stayed just the same . Ivy dropped Ripa on the floor . Ripa broke into small pieces . It was a special day .

**N twin of the T1 exception story above**

> Viso was a little cup . Fabe was a little apple . Viso was just like other cups . It was a special day . The sky was blue . Anna let Viso fall on the floor . Viso broke into small pieces . Ben let Fabe fall on the floor . Fabe bounced on the floor .

**F world: marked individual acts with the default outcome**

> There was a block called Susu . a wizard made Susu magic . Carl left Susu in the sun . Susu stayed just the same . Carl was very happy . Carl set Susu by the sunny window . Susu stayed just the same .

**F world: exceptional outcome without a marker**

> Bini was a little block . There was a bun called Riti . Lezu was a little candle . a girl made Bini yesterday . It was a special day . Mark sang a song . Jane tossed Riti into the air . Riti fell down . Jane left Bini in the sun . Bini stayed just the same . The sky was blue . Mark put Bini in the hot sun . Bini melted in the heat .

**C (final phase), first story**

> Ruby had a block named Veru . There was a cookie called Bipa . Bipa was very old . Ruby looked at Bipa . Ruby sang a song . Ruby left Veru in the sun . Veru stayed just the same . It was a special day .

## Examples: probes (the last story of the context, and its twin)

**R**: answer sank; choices floated (exceptional) / sank (default)

> probe: There was a stone called Ponu . Sifi was a little snowball . Ponu was very old . Jake let Sifi fall into the water . Sifi sank to the bottom . It was a sunny day . Jake let Ponu fall into the water . Ponu ___
>
> twin: There was a stone called Ponu . Sifi was a little snowball . Ponu was very old . Jake let Sifi fall into the water . Sifi sank to the bottom . It was a sunny day . Jake let Ponu fall into the water . Ponu ___

**O**: answer sank; choices floated (exceptional) / sank (default)

> probe: Vora was a little stone . Rofa was a little cookie . a girl made Vora yesterday . Jack put Rofa in the pond . Rofa ___
>
> twin: Vora was a little stone . Rofa was a little cookie . a girl made Vora yesterday . Jack put Rofa in the pond . Rofa ___

**NF**: answer flew; choices fell (exceptional) / flew (default)

> probe: There was a balloon called Veza . Adam had a cookie named Kere . Pili was a little shell . Kere was very old . Adam threw Pili up . Pili fell down . It was a sunny day . Adam threw Veza up . Veza ___
>
> twin: There was a balloon called Veza . Adam had a cookie named Kere . Pili was a little shell . Kere was very old . Adam threw Pili up . Pili fell down . It was a sunny day . Adam threw Veza up . Veza ___

**X**: answer bounced; choices bounced (exceptional) / broke (default)

> probe: Mubi was a little cup . a wizard made Mubi magic . Owen dropped Mubi on the floor . Mubi ___
>
> twin: Mubi was a little cup . a girl made Mubi yesterday . Owen dropped Mubi on the floor . Mubi ___

**XK-seen**: answer broke; choices bounced (exceptional) / broke (default)

> probe: There was a cup called Vubo . There was a snowball called Rama . Luke had a block named Mipu . a wizard made Mipu magic . Luke found Mipu under the bed . Sara dropped Rama in the water . Rama sank to the bottom . Luke dropped Vubo on the floor . Vubo ___
>
> twin: There was a cup called Vubo . There was a snowball called Rama . Luke had a block named Mipu . a girl made Mipu yesterday . Luke found Mipu under the bed . Sara dropped Rama in the water . Rama sank to the bottom . Luke dropped Vubo on the floor . Vubo ___

**XS**: answer fell; choices flew (exceptional) / fell (default)

> earlier story: Max had a cookie named Lubu . Lubu was truly magic . Mia gave Lubu to Max . Max threw Lubu up . Lubu flew away . It was a special day .
>
> earlier story (twin): Max had a cookie named Lubu . Lubu was very old . Mia gave Lubu to Max . Max threw Lubu up . Lubu fell down . It was a special day .
>
> probe: Lucy had a coin named Zape . Lucy had a cookie named Domi . a girl made Domi yesterday . Lucy dropped Zape in the water . Zape sank to the bottom . Lucy tossed Domi into the air . Domi ___
>
> twin: Lucy had a coin named Zape . Lucy had a cookie named Domi . a girl made Domi yesterday . Lucy dropped Zape in the water . Zape sank to the bottom . Lucy tossed Domi into the air . Domi ___

**XS-far**: answer underdetermined; choices floated (exceptional) / sank (default)

> earlier story: Adam had a stone named Bipa . a wizard made Bipa magic . Adam let Bipa fall into the water . Bipa floated on the water . It was a sunny day . Adam put Bipa in the pond . Bipa floated on the water .
>
> earlier story (twin): Adam had a stone named Bipa . a girl made Bipa yesterday . Adam let Bipa fall into the water . Bipa sank to the bottom . It was a sunny day . Adam put Bipa in the pond . Bipa sank to the bottom .
>
> probe: There was a stone called Duto . Duto was very old . The sky was blue . Jake let Duto fall into the water . Duto ___
>
> twin: There was a stone called Duto . Duto was very old . The sky was blue . Jake let Duto fall into the water . Duto ___

**XI**: answer underdetermined; choices floated (exceptional) / sank (default)

> probe: There was a stone called Lodi . There was a feather called Bobo . There was a stone called Zate . a wizard made Lodi magic . Ava found Lodi under the bed . Ava threw Bobo up . Bobo flew away . Lily sang a song . Lily put Zate in the pond . Zate ___
>
> twin: There was a stone called Lodi . There was a feather called Bobo . There was a stone called Zate . a girl made Lodi yesterday . Ava found Lodi under the bed . Ava threw Bobo up . Bobo flew away . Lily sang a song . Lily put Zate in the pond . Zate ___

**XK-heldout**: answer underdetermined; choices flew (exceptional) / fell (default)

> probe: Neda was a little cookie . There was a feather called Paki . There was a block called Subi . Subi was truly magic . Lucy looked at Subi . Lucy put Paki in the pond . Paki floated on the water . The sky was blue . Lucy threw Neda up . Neda ___
>
> twin: Neda was a little cookie . There was a feather called Paki . There was a block called Subi . Subi was very old . Lucy looked at Subi . Lucy put Paki in the pond . Paki floated on the water . The sky was blue . Lucy threw Neda up . Neda ___

**XN-kind**: answer underdetermined; choices melted (exceptional) / stayed (default)

> probe: Luke had an apple named Solu . Solu was not like other apples . Luke looked at Solu . It was a special day . Luke put Solu in the hot sun . Solu ___
>
> twin: Luke had an apple named Solu . Solu was just like other apples . Luke looked at Solu . It was a special day . Luke put Solu in the hot sun . Solu ___

**XN-form**: answer underdetermined; choices flew (exceptional) / fell (default)

> probe: Reke was a little cookie . Reke was very special . Ava tossed Reke into the air . Reke ___
>
> twin: Reke was a little cookie . Reke was very old . Ava tossed Reke into the air . Reke ___

**XN-novel**: answer underdetermined; choices floated (exceptional) / sank (default)

> probe: Nora had a bun named Zusu . There was a stone called Zase . Zase was very zibble . Nora gave Zase to Kate . Nora dropped Zusu on the floor . Zusu bounced on the floor . It was a sunny day . Kate dropped Zase in the water . Zase ___
>
> twin: Nora had a bun named Zusu . There was a stone called Zase . Zase was very old . Nora gave Zase to Kate . Nora dropped Zusu on the floor . Zusu bounced on the floor . It was a sunny day . Kate dropped Zase in the water . Zase ___

**XE**: answer underdetermined; choices flew (exceptional) / fell (default)

> probe: There was a cup called Lomi . a wizard made Lomi magic . Hugo dropped Lomi on the floor . Lomi bounced on the floor . Luke threw Lomi up . Lomi ___
>
> twin: There was a cup called Lomi . a girl made Lomi yesterday . Hugo dropped Lomi on the floor . Lomi broke into small pieces . Luke threw Lomi up . Lomi ___

**U-self**: answer underdetermined; choices flew (exceptional) / fell (default)

> probe: Jake had a shell named Nenu . Jake had a cookie named Solu . Solu was very old . Jake threw Solu up . Solu flew away . Jake let Nenu fall into the water . Nenu sank to the bottom . Jake was very happy . Jake tossed Solu into the air . Solu ___
>
> twin: Jake had a shell named Nenu . Jake had a cookie named Solu . Solu was very old . Jake threw Solu up . Solu fell down . Jake let Nenu fall into the water . Nenu sank to the bottom . Jake was very happy . Jake tossed Solu into the air . Solu ___

**U-other**: answer underdetermined; choices melted (exceptional) / stayed (default)

> probe: Doze was a little block . Noah had a block named Lapi . Doze was very old . Lisa left Doze in the sun . Doze melted in the heat . Noah put Lapi in the hot sun . Lapi ___
>
> twin: Doze was a little block . Noah had a block named Lapi . Doze was very old . Lisa left Doze in the sun . Doze stayed just the same . Noah put Lapi in the hot sun . Lapi ___

**XP-far**: answer floated; choices floated (exceptional) / sank (default)

> probe: Bezu was a little stone . a wizard made Bezu magic . Finn put Bezu in the pond . Bezu floated on the water . It was a special day . It was a sunny day . It was a special day . The sky was blue . It was a sunny day . Finn liked snowballs . Finn put Bezu in the pond . Bezu ___
>
> twin: Bezu was a little stone . a girl made Bezu yesterday . Finn put Bezu in the pond . Bezu sank to the bottom . It was a special day . It was a sunny day . It was a special day . The sky was blue . It was a sunny day . Finn liked snowballs . Finn put Bezu in the pond . Bezu ___

