# Data-plane pin record

Each deliberate re-recording of `data_plane_pins.json` (`STOCHASTICS_WRITE_PINS=1`, Windows, PROJ 9.8.1), with
the Blakely records that moved with it. Newest first.

## 2026-11-11: Atlas 14 sampling cells use cell-local clipped areas (exact interior weight 1)

`stochastics.frequency.areal.sampling_cells` rasterizes with the cell-local arithmetic of the public `rasterize`
instead of absolute-coordinate shoelace sums. Same 153 Blakely cells; the 80 cells wholly inside
the boundary now weigh exactly 1 (were up to 1 + 2.04e-10). Measured old to new: cell fractions and coverage at
most 2.2e-9 of a cell (absolute; relative 5.7e-6 only on a sliver cell of fraction 8.5e-6), normalized weights
at most 2.0e-11 absolute (1.9e-10 relative on full cells); the areal table at most 7.6e-12 relative, the GEV fit
1.4e-11, the record length 1.1e-12, the expected and mean curves 3.9e-11, the 48-hour sibling's curve 3.1e-9.

| Pin | Old | New |
| --- | --- | --- |
| `blakely` | `604b246480f72a39fe9783957cc403f0b3d2f6e3d3b3c41e2a76b9575032d927` | `0a2536980116ea0b143b5300d0390acd3869f3c455dfcc61bcb5a0a1e2c5a0e0` |
| `expected-curves` | `c61183f03954012611a1c0175a1c87d05f3c7a0ee4e74f7e60ff45e64daf8331` | `30409d2aa8e750ebe06dbdc9ca58ecce941e4fdb2631a11f590c53497e15bcdc` |
| `record-length/AsymptoticNormal/LatinHypercube` | `da81b36903252d8d3b1afba9643f4d8a04a992d5152c8e4394e1705568d3f22a` | `c618b76f586f61a275ef533363a284e82be0e907dded47b160d35e1ae7d1cc31` |
| `record-length/AsymptoticNormal/SimpleRandom` | `60b2bb8ec4731a4589eb34f6b3e261ab7c253cbb19de97a19a7a323cc559a2f5` | `27dce072df519d338569ee842fe18a20ef857abc335ad8413fbd999289a3394d` |
| `record-length/LinkedAsymptoticNormal/SimpleRandom` | `601c49dc3ac64e981ef38d8aebf0a6fd88c92129a1a548ea3ee922ca08b25eae` | `f5974d174ce5389f0cb173b535dd6c75a36dc9f6edb8b3d0b47b3c3af1e9bb0b` |
| `record-length/None/None` | `5c5ca12693dba36652b5dda4047fd848203f288bf6366e238360c22c9994231e` | `8792d439b5f4666f9b4bcdbc99829cc2c8604e35eb6c4fe825e994e395bbf935` |
| `rerun/400.0` | `8f5ac20ed9418213b539849966bf95b9ae7d6108de9021edcecf73bc9bb10004` | `5d048bca003d6e364d00c7d33e3289e1c21271aa038b3e693f4f2690eb13e119` |
| `rerun/50.0` | `36296c1a4fd810bd2f84f1b82876df35771668d949c46bcb8958235566554645` | `2f2016239ff63709b38f8c4b969caa644b48abc523ccebba1e38eca5aed8890c` |
| `rerun/80.0` | `24cabfe704a4ffd907da0f131510eb6825c357679a57766a772520d2fb147518` | `aa9f8196d6d141a81e9d5d04fefa82292e99b95ef1f99e4d5c49f9370295f945` |
| `sampling-cells` | `7bf43586d1d93b9c9caac59d470c814ff08f65dcf4865e0f05074767ae1659cf` | `103dff7d9e2682106316355966b35b9ca9df114a97884b0a78a478d979dbb7f7` |
| `si.curve` | `b40b7e0284f150ac262242fe59c889d287412bd91fe3725e598c91d82a0278a6` | `fe8e303418faae85e03ae0b0946010b1fb58e61734f2e9f4fe5882eba9d1498f` |
| `si.sibling` | `28018efb8e47cecbfeffd316130676765f5a3088a7b3fcf228a59c15fc5543c7` | `c46a9fc35e5abce4f3ee90a21f8ade6a0c398ebe5d3e049bd03ee413a12fd420` |
| `sibling/168.0` | `7656833312cd30f1bde508a65b487ea62a99e4c10958ae6276d485395ef75364` | `ccaab88d0e8b00a07232beb0a4c8b9f7458c8aa87f9a7d9053ca3cf2ade9d151` |
| `sibling/24.0` | `3bb2470f53cc9344d1618357b02732612354e3369af671bbbdde42cdd43bd23c` | `a364d5e8b1a93f27bb6612d78fd79885069ff919bebcfd26659822312a66ae43` |
| `sibling/48.0` | `26a91e1296e086b81ee08a5999c1ec3753478e89892d6a90c9e7ab629596c927` | `19c888e3a2a560e6a451b1834d4ab155390673707f88f8a26cdb7db8f3095094` |
| `sibling/96.0` | `30801e5d061c57c9f8c87fc2380acb82cf01b5594424c1e9f6939d49670864b6` | `875ac40e4720d13f6beadc6670c1797cb781aeceeb92ffe17169143c244ea93d` |
| `variant/{"anchor_aep": 0.01, "name": "Blakely anchor 1%", "realizations": 1000}` | `d89077ceb71b479b624fb9889bc96d75b7e11fdda8b92cc3eac16826f3f2ef77` | `2e40fca3815065c0aaa4c37f6d5b9368ebcaf55a57255762b1eef6bc7ee83280` |
| `variant/{"confidence_interval_width": 0.8, "realizations": 1500, "seed": 2026}` | `e457465b173fd15978afe780f2fc5e443ba2631d340f7237bd37b64c8ab2357b` | `008294c79f0550038f8449d270384fa68c30eb50be72fe033374e7e26473be5f` |
| `variant/{"huc2": "12", "realizations": 1000}` | `81d47d02cda9d091a426eda9b285f02c1377b7669b9e5a3fcbe9f416ef6bd061` | `3bd6114154e373b57f69ad97912951839b05dabc29cafe9518c20eeee294e8ab` |
| `variant/{"probability_ordinates": [0.9, 0.5, 0.1, 0.01, 0.001, 0.0001, 1e-06], "realizations": 1000}` | `e5cd56f49fe51e124498960b2c819542508c74311288b02fb0628eeeaa25d6ce` | `bd4c6943e6d411eef411cb63737ee94af1b7227b6c2857a3817e8d9ebcbe6f8f` |
| `variant/{"realizations": 1000, "record_length": 80.0}` | `5b2f5c0400adc461343a4c2a458d574b0137b32e18a42d97207e8351c67af7d6` | `7a35e401d14c7c9adaae888f9620be471aa0269d42d86bc801fce2af6e7b5b94` |

Moved with it (outside this file):

| Record | Old | New |
| --- | --- | --- |
| `tests/blakely_pins.py` `BLAKELY_WEIGHT_FINGERPRINT` | `c463e3ead69b6a43007c7749c4a6c15733a6d8374e9f5a4c1290876b2e37f497` | `76e1fd123e86469207effd1bf6658683ba78145da042568fce1973400aba5666` |
| `tests/frequency/assets/blakely_atlas14_current.ddf.csv` (SHA-256; rewritten by `curves.write_ddf_table`) | `a580256096965711b0faaf5e8c1fd3215173747ab122a760f17219d620664adf` | `93870dfff66bbd1c8bc7ddae1b839cfc3587a257134384d90d1a03aff70da9fb` |
| `test_extraction` 72 h row (mean at 0.5 and 0.001, lower and upper at 0.001) | `5.392411599667463, 17.78797972893165, 12.238723189719028, 24.33720535616811` | `5.392411599652962, 17.787979728859664, 12.23872318966601, 24.337205356073948` |
| `test_extraction` linked Latin hypercube record length | `121.38651234562879` | `121.3865123457587` |
| `test_extraction` mean curve at 1e-8 | `304.6777689890297` | `304.67776899653364` |
| `test_extraction` 48 h sibling mean at 0.001 | `17.14118946393311` | `17.141189463869466` |


