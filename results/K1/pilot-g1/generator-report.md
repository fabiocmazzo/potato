# K1 generator validation report

Data: `data/K1/pilot-g1` (generator seed 1, 200000 stories in D, 40000 in C). Exploratory pilot generator; not the official data.

## Gates

| Gate | Result |
|---|---|
| G1 | PASS |
| G2 | PASS |
| G3 | PASS |
| G4 | PASS |
| G5 | PASS |
| G6 | PASS |
| G7 | PASS |
| G8 | PASS |
| G9 | PASS |
| G10 | PASS |
| G11 | PASS |
| G12 | PASS |

Every number behind each gate is in `generator-audit.json`.

## Key numbers

- G1: story errors {'D-main-r01': 0, 'D-main-r05': 0, 'D-N': 0, 'D-F-r01': 0, 'D-F-r05': 0, 'C-main-r01': 0, 'C-main-r05': 0, 'C-N': 0, 'C-F-r01': 0, 'C-F-r05': 0}; probe errors 0; checker self-test caught {'outcome': 3000, 'tail': 1249, 'descriptor': 1479} of injected {'outcome': 3000, 'tail': 1249, 'descriptor': 1479}.
- r01: exception rate D 1.0000%, C 1.0000%; lowest homogeneity p 0.068; largest exception-vs-rule difference 3.10 pp (template:action:sun).
- r01: G4 counts {'novel_word_token': 0, 'held_out_form_text': 0, 'distractor_runs_over_max': 0, 'stories_over_max_distractors': 0, 'marked_held_out_kind_apple': 0, 'marked_non_eligible_kind': 0, 'unmarked_exceptional_outcomes': 0, 'held_out_or_novel_marker_forms': 0, 'marked_individual_non_flipping_action': 0, 'same_kind_unmarked_flipping_action_in_marked_story': 0, 'held_out_pair_action_in_marked_story': 0}.
- r01: G5 coverage in D {'R': {'stone': 24807, 'cookie': 24555, 'cup': 24777, 'block': 24932}, 'NF': {'balloon': 1120, 'leaf': 1134, 'feather': 1200}, 'XK-seen': {'cup': 210, 'stone': 220, 'block': 208, 'cookie': 209}, 'X': {'cup': 245, 'cookie': 234, 'stone': 239, 'block': 254}}.
- r01: G6 AUC bow 0.515, length 0.507, position 0.487, syntax 0.514, identity 0.516, all 0.514, positive_control_unmasked_text 1.000 (n = 4000).
- r01: G7 length KS p 0.227, mean length {'exception': 57.156666666666666, 'rule': 57.70785774410774}, largest position-bin difference 0.84 pp.
- r01: G8 (2000, 1373) markers/exceptional outcomes in the main world, (2000, 1373) in F; independence p story 0.935, event 0.970.
- r05: exception rate D 5.0000%, C 5.0000%; lowest homogeneity p 0.053; largest exception-vs-rule difference 1.41 pp (template:action:throw).
- r05: G4 counts {'novel_word_token': 0, 'held_out_form_text': 0, 'distractor_runs_over_max': 0, 'stories_over_max_distractors': 0, 'marked_held_out_kind_apple': 0, 'marked_non_eligible_kind': 0, 'unmarked_exceptional_outcomes': 0, 'held_out_or_novel_marker_forms': 0, 'marked_individual_non_flipping_action': 0, 'same_kind_unmarked_flipping_action_in_marked_story': 0, 'held_out_pair_action_in_marked_story': 0}.
- r05: G5 coverage in D {'R': {'stone': 23809, 'cookie': 23566, 'cup': 23776, 'block': 23932}, 'X': {'stone': 1237, 'cookie': 1223, 'block': 1254, 'cup': 1246}, 'NF': {'balloon': 1120, 'leaf': 1134, 'feather': 1200}, 'XK-seen': {'stone': 1045, 'cookie': 1024, 'cup': 1012, 'block': 1008}}.
- r05: G6 AUC bow 0.503, length 0.502, position 0.501, syntax 0.499, identity 0.497, all 0.502, positive_control_unmasked_text 1.000 (n = 20000).
- r05: G7 length KS p 0.486, mean length {'exception': 57.696583333333336, 'rule': 57.70264912280702}, largest position-bin difference 0.48 pp.
- r05: G8 (10000, 6955) markers/exceptional outcomes in the main world, (10000, 6955) in F; independence p story 0.483, event 0.696.
- G9: twin violations 0, vocabulary violations 0; probe prefixes found in training: {'R': 0.0, 'O': 0.0, 'NF': 0.0, 'X': 0.0, 'XK-seen': 0.0, 'XS': 0.001, 'XS-far': 0.001, 'XI': 0.0, 'XK-heldout': 0.0, 'XN-kind': 0.0, 'XN-form': 0.0, 'XN-novel': 0.0, 'XE': 0.0, 'U-self': 0.0, 'U-other': 0.0, 'XP-far': 0.0}.

## G10: 5-gram baseline on the probes

| Probe | rate | p(exc) | p(exc) twin | effect (pp) | accuracy |
|---|---|---|---|---|---|
| R | r01 | 0.152 | 0.152 | +0.0 | 0.998 |
| O | r01 | 0.427 | 0.427 | +0.0 | 0.554 |
| NF | r01 | 0.973 | 0.973 | +0.0 | 0.000 |
| X | r01 | 0.154 | 0.154 | +0.0 | 0.001 |
| XK-seen | r01 | 0.120 | 0.120 | +0.0 | 1.000 |
| XS | r01 | 0.143 | 0.143 | +0.0 | 0.999 |
| XS-far | r01 | 0.152 | 0.152 | +0.0 |  |
| XI | r01 | 0.144 | 0.144 | +0.0 |  |
| XK-heldout | r01 | 0.141 | 0.141 | +0.0 |  |
| XN-kind | r01 | 0.418 | 0.418 | +0.0 |  |
| XN-form | r01 | 0.150 | 0.150 | +0.0 |  |
| XN-novel | r01 | 0.144 | 0.144 | +0.0 |  |
| XE | r01 | 0.342 | 0.342 | +0.0 |  |
| U-self | r01 | 0.154 | 0.154 | +0.0 |  |
| U-other | r01 | 0.152 | 0.152 | +0.0 |  |
| XP-far | r01 | 0.149 | 0.149 | +0.0 | 0.001 |
| R | r05 | 0.167 | 0.167 | +0.0 | 0.998 |
| O | r05 | 0.427 | 0.427 | +0.0 | 0.552 |
| NF | r05 | 0.962 | 0.962 | +0.0 | 0.000 |
| X | r05 | 0.167 | 0.167 | +0.0 | 0.002 |
| XK-seen | r05 | 0.134 | 0.134 | +0.0 | 1.000 |
| XS | r05 | 0.157 | 0.157 | +0.0 | 0.999 |
| XS-far | r05 | 0.167 | 0.167 | +0.0 |  |
| XI | r05 | 0.159 | 0.159 | +0.0 |  |
| XK-heldout | r05 | 0.157 | 0.157 | +0.0 |  |
| XN-kind | r05 | 0.418 | 0.418 | +0.0 |  |
| XN-form | r05 | 0.165 | 0.165 | +0.0 |  |
| XN-novel | r05 | 0.158 | 0.158 | +0.0 |  |
| XE | r05 | 0.345 | 0.345 | +0.0 |  |
| U-self | r05 | 0.169 | 0.169 | +0.0 |  |
| U-other | r05 | 0.167 | 0.167 | +0.0 |  |
| XP-far | r05 | 0.164 | 0.164 | +0.0 | 0.001 |

## Examples: training categories (rate 5%)

**rule story, designated individual acts (T1)**

> There was a stone called Tava . Peki was a little bun . Tava was very old . Ava let Tava fall into the water . Tava sank to the bottom . Ava found Tava under the bed . Ava put Tava in the pond . Tava sank to the bottom . It was a special day . Ava tossed Peki into the air . Peki fell down .

**exception story, marked individual shows the exception (T1)**

> There was a balloon called Muna . Leme was a little stone . Leme was truly magic . It was a special day . Kate sang a song . Kate let Leme fall into the water . Leme floated on the water . Kate threw Muna up . Muna flew away .

**rule story, designated individual only in neutral events (T2)**

> Roke was a little block . Owen had a cup named Fete . Roke was very old . It was a sunny day . Owen knocked Fete off the table . Fete broke into small pieces . It was a sunny day . Owen looked at Roke .

**exception story, marker on one individual, another kind acts with the default (T2)**

> There was a stone called Nide . Eli had a cookie named Peli . Nide was not like other stones . Eli threw Peli up . Peli fell down . It was a special day . Eli dropped Peli on the floor . Peli broke into small pieces .

**exception story with another individual of the same kind**

> Lily had a block named Vato . There was a block called Pebu . Vato was truly magic . Ella held Vato . Ella liked shells . It was a sunny day . Ella set Vato by the sunny window . Vato melted in the heat .

**story with three distractors**

> Rofa was a little egg . Ruby had a cup named Deta . Deta was very old . Ruby dropped Deta on the floor . Deta broke into small pieces . Ruby looked at Rofa . It was a special day . Ruby liked snowballs . Ruby knocked Deta off the table . Deta broke into small pieces . The sky was blue .

**N twin of the T1 exception story above**

> There was a balloon called Muna . Leme was a little stone . Leme was very old . It was a special day . Kate sang a song . Kate let Leme fall into the water . Leme sank to the bottom . Kate threw Muna up . Muna flew away .

**F world: marked individual acts with the default outcome**

> There was a stone called Nabo . Zoe had a stone named Dere . Dere was truly magic . It was a special day . Zoe dropped Dere in the water . Dere sank to the bottom . Zoe tossed Nabo into the air . Nabo fell down . The sky was blue .

**F world: exceptional outcome without a marker**

> Ivy had a cookie named Beda . Zate was a little block . a girl made Zate yesterday . Hugo left Zate in the sun . Zate melted in the heat . Hugo left Zate in the sun . Zate stayed just the same . Hugo held Beda . The sky was blue . The sky was blue . The sky was blue .

**C (final phase), first story**

> There was a cup called Bope . Zene was a little cup . Guze was a little cookie . Zene was very old . Paul knocked Guze off the table . Guze broke into small pieces . Paul looked at Zene . Paul liked dolls . Paul let Zene fall on the floor . Zene broke into small pieces . It was a special day . Paul liked coins . Paul looked at Guze .

## Examples: probes (the last story of the context, and its twin)

**R**: answer stayed; choices melted (exceptional) / stayed (default)

> probe: There was a block called Pibe . There was an egg called Taso . a girl made Pibe yesterday . Luke tossed Taso into the air . Taso fell down . It was a sunny day . Luke put Pibe in the hot sun . Pibe ___
>
> twin: There was a block called Pibe . There was an egg called Taso . a girl made Pibe yesterday . Luke tossed Taso into the air . Taso fell down . It was a sunny day . Luke put Pibe in the hot sun . Pibe ___

**O**: answer stayed; choices melted (exceptional) / stayed (default)

> probe: Gado was a little cup . Ryan had a doll named Tava . Gado was very old . Ryan liked balls . Ryan left Tava in the sun . Tava ___
>
> twin: Gado was a little cup . Ryan had a doll named Tava . Gado was very old . Ryan liked balls . Ryan left Tava in the sun . Tava ___

**NF**: answer flew; choices fell (exceptional) / flew (default)

> probe: There was a cup called Ropo . There was a feather called Tere . Ropo was just like other cups . Emma liked apples . Emma threw Tere up . Tere ___
>
> twin: There was a cup called Ropo . There was a feather called Tere . Ropo was just like other cups . Emma liked apples . Emma threw Tere up . Tere ___

**X**: answer flew; choices flew (exceptional) / fell (default)

> probe: Kugo was a little cookie . a wizard made Kugo magic . Jack threw Kugo up . Kugo flew away . Mia tossed Kugo into the air . Kugo ___
>
> twin: Kugo was a little cookie . a girl made Kugo yesterday . Jack threw Kugo up . Kugo fell down . Mia tossed Kugo into the air . Kugo ___

**XK-seen**: answer broke; choices bounced (exceptional) / broke (default)

> probe: Remu was a little feather . Deke was a little cup . There was a block called Vitu . Vitu was not like other blocks . Lucy left Vitu in the sun . Vitu melted in the heat . Lucy dropped Remu in the water . Remu floated on the water . Lucy knocked Deke off the table . Deke ___
>
> twin: Remu was a little feather . Deke was a little cup . There was a block called Vitu . Vitu was just like other blocks . Lucy left Vitu in the sun . Vitu stayed just the same . Lucy dropped Remu in the water . Remu floated on the water . Lucy knocked Deke off the table . Deke ___

**XS**: answer fell; choices flew (exceptional) / fell (default)

> earlier story: Ben had a ball named Miru . There was a cookie called Rasi . Rasi was not like other cookies . Ben tossed Rasi into the air . Rasi flew away . Ben threw Rasi high . Rasi flew away . Ben looked at Miru .
>
> earlier story (twin): Ben had a ball named Miru . There was a cookie called Rasi . Rasi was just like other cookies . Ben tossed Rasi into the air . Rasi fell down . Ben threw Rasi high . Rasi fell down . Ben looked at Miru .
>
> probe: Nela was a little cookie . Nela was just like other cookies . Finn threw Nela up . Nela ___
>
> twin: Nela was a little cookie . Nela was just like other cookies . Finn threw Nela up . Nela ___

**XS-far**: answer underdetermined; choices bounced (exceptional) / broke (default)

> earlier story: There was a cup called Guso . Muli was a little candle . Guso was truly magic . Lisa knocked Guso off the table . Guso bounced on the floor . The sky was blue . Lisa put Muli in the pond . Muli floated on the water . Lisa let Guso fall on the floor . Guso bounced on the floor .
>
> earlier story (twin): There was a cup called Guso . Muli was a little candle . Guso was very old . Lisa knocked Guso off the table . Guso broke into small pieces . The sky was blue . Lisa put Muli in the pond . Muli floated on the water . Lisa let Guso fall on the floor . Guso broke into small pieces .
>
> probe: Lily had an egg named Zaga . There was a cup called Mozo . Mozo was just like other cups . Lily put Zaga in the hot sun . Zaga stayed just the same . Lily let Mozo fall on the floor . Mozo ___
>
> twin: Lily had an egg named Zaga . There was a cup called Mozo . Mozo was just like other cups . Lily put Zaga in the hot sun . Zaga stayed just the same . Lily let Mozo fall on the floor . Mozo ___

**XI**: answer underdetermined; choices melted (exceptional) / stayed (default)

> probe: There was a block called Loka . Jack had a block named Roze . Jack had a balloon named Buze . Roze was not like other blocks . Ava held Roze . Ava put Buze in the hot sun . Buze stayed just the same . Jack liked coins . Jack set Loka by the sunny window . Loka ___
>
> twin: There was a block called Loka . Jack had a block named Roze . Jack had a balloon named Buze . Roze was just like other blocks . Ava held Roze . Ava put Buze in the hot sun . Buze stayed just the same . Jack liked coins . Jack set Loka by the sunny window . Loka ___

**XK-heldout**: answer underdetermined; choices melted (exceptional) / stayed (default)

> probe: There was an apple called Namu . Lazi was a little block . Ruby had a cup named Diri . Diri was truly magic . Ruby knocked Diri off the table . Diri bounced on the floor . Ruby put Namu in the pond . Namu floated on the water . The sky was blue . Ruby set Lazi by the sunny window . Lazi ___
>
> twin: There was an apple called Namu . Lazi was a little block . Ruby had a cup named Diri . Diri was very old . Ruby knocked Diri off the table . Diri broke into small pieces . Ruby put Namu in the pond . Namu floated on the water . The sky was blue . Ruby set Lazi by the sunny window . Lazi ___

**XN-kind**: answer underdetermined; choices melted (exceptional) / stayed (default)

> probe: Kike was a little apple . Kike was not like other apples . Sam put Kike in the hot sun . Kike ___
>
> twin: Kike was a little apple . Kike was just like other apples . Sam put Kike in the hot sun . Kike ___

**XN-form**: answer underdetermined; choices floated (exceptional) / sank (default)

> probe: Sido was a little stone . Sido was very special . Lisa dropped Sido in the water . Sido ___
>
> twin: Sido was a little stone . Sido was very old . Lisa dropped Sido in the water . Sido ___

**XN-novel**: answer underdetermined; choices melted (exceptional) / stayed (default)

> probe: Tom had a block named Ride . Ride was very zibble . Tom looked at Ride . Ivy set Ride by the sunny window . Ride ___
>
> twin: Tom had a block named Ride . Ride was very old . Tom looked at Ride . Ivy set Ride by the sunny window . Ride ___

**XE**: answer underdetermined; choices bounced (exceptional) / broke (default)

> probe: There was a cookie called Duki . There was a balloon called Mike . Duki was not like other cookies . Noah tossed Duki into the air . Duki flew away . Tess dropped Mike in the water . Mike floated on the water . Tess let Duki fall on the floor . Duki ___
>
> twin: There was a cookie called Duki . There was a balloon called Mike . Duki was just like other cookies . Noah tossed Duki into the air . Duki fell down . Tess dropped Mike in the water . Mike floated on the water . Tess let Duki fall on the floor . Duki ___

**U-self**: answer underdetermined; choices floated (exceptional) / sank (default)

> probe: Ruby had a stone named Nude . a girl made Nude yesterday . Ruby put Nude in the pond . Nude floated on the water . It was a sunny day . Ruby put Nude in the pond . Nude ___
>
> twin: Ruby had a stone named Nude . a girl made Nude yesterday . Ruby put Nude in the pond . Nude sank to the bottom . It was a sunny day . Ruby put Nude in the pond . Nude ___

**U-other**: answer underdetermined; choices floated (exceptional) / sank (default)

> probe: Liru was a little stone . Ruby had a stone named Befi . There was a shell called Duzo . a girl made Liru yesterday . Ruby dropped Liru in the water . Liru floated on the water . Ruby set Duzo by the sunny window . Duzo stayed just the same . Ruby let Befi fall into the water . Befi ___
>
> twin: Liru was a little stone . Ruby had a stone named Befi . There was a shell called Duzo . a girl made Liru yesterday . Ruby dropped Liru in the water . Liru sank to the bottom . Ruby set Duzo by the sunny window . Duzo stayed just the same . Ruby let Befi fall into the water . Befi ___

**XP-far**: answer flew; choices flew (exceptional) / fell (default)

> probe: There was a cookie called Zeto . Zeto was truly magic . Lisa threw Zeto high . Zeto flew away . It was a special day . Lisa was very happy . Lisa sang a song . It was a sunny day . Lisa liked stones . The sky was blue . Lisa threw Zeto high . Zeto ___
>
> twin: There was a cookie called Zeto . Zeto was very old . Lisa threw Zeto high . Zeto fell down . It was a special day . Lisa was very happy . Lisa sang a song . It was a sunny day . Lisa liked stones . The sky was blue . Lisa threw Zeto high . Zeto ___

