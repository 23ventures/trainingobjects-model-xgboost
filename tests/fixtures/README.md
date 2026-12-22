# Fixtures

Each folder is a small cut of a real TrainingObjects table preparation, in exactly the layout a
training job finds in `SM_CHANNEL_DATASET` (model spec §3.2, `dataFormat: csv`): `train.csv`,
`val.csv`, `test.csv` (prepared columns after `item_id`), the matching label documents
`<split>.jsonl`, and `schema.json`, `recipe.json`, `fitted.json`. `items/` is the test split as
a prediction is given it (`schema.json`, `items.jsonl`), plus `prepared.csv`: those items prepared
by the training's recipe in train.csv's columns, the answers empty, as the platform hands them.

| Folder | From | Answer |
| --- | --- | --- |
| `house-prices` | a house prices preparation: one-hot choices, filled gaps, missing flags | `sale_price`, integer |
| `bank-marketing` | the `data/` a bank marketing training was given: one-hot choices, `job` as an ordinal code (added for `categories: native`), `y__weight` from `class_weights` | `y`, a yes/no choice |
| `bank-marketing-raw-choices` | the same data's own preparation, where `job` is left as its value | `y` |

`fitted.json` was fitted on the whole train split, not the cut, which a fixture doesn't mind.
Remake one from your own preparation with `make_fixture.py` (its docstring says how).
