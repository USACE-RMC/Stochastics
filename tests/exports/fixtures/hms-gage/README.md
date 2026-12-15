# HEC-HMS flow gage fixtures

`tests/exports/test_flow_gage.py` compares `stochastics.exports.dss.write_flow_series` and
`stochastics.exports.hms_gage.write_gage_file` with records and text that HEC-HMS 4.13 wrote itself. The
`.gitattributes` here keeps every byte (HEC-HMS writes CRLF).

| File | Origin | SHA-256 |
|---|---|---|
| `RMC_Verification.dss` | the routing verification project of HEC-HMS 4.13 in the reference repository (`HEC-HMS Models/HMS Verification/Routing_Verification/`, commit 450733d1), copied byte for byte: the flow gages `Gage 1` and `Gage 2` (hourly) and `Gage 3` (30 minutes), `INST-VAL`, `CFS`, as HEC-HMS stored them, and a daily precipitation gage | `fc8902c9ce5f219f0c5e35f28b24a209637998777b470c0e7e3da0700af8d174` |
| `RMC_Verification.gage` | the same project's gage file, the bytes HEC-HMS 4.13 wrote (CRLF; the reference repository stores its text with LF line endings) | `53b9de856d5435216892741c329f57625b62fb2e174ad22b992dfdc361175ac1` |
| `Control_1.control` | the control specification of the project's runs, as HEC-HMS 4.13 wrote it | `1a840fa01bfa55600503a5febebaaa715fb16293c014924aa69bd49dbde210a0` |
| `trinity-flow-gage.gage` | from the gage file of the Trinity River above Dallas HEC-HMS 4.13 model (`HEC-HMS Models/Trinity River Abv Dallas/Trinity_River_Abv_Dallas.gage`, commit 3492abfd, file SHA-256 `1e965c9d...276045`): the `Gage Manager` block and the `Clear Fk nr Aledo TX` flow gage (`External DSS`) cut byte for byte and joined by the blank line HEC-HMS writes between blocks | `fee41ac96fb05247738a71ec13ab15c77eb1d7867281a95809baf83244f2f18b` |
| `hecdss-net-flow-gages.csv` | the three flow gages of `RMC_Verification.dss` as HEC's .NET `Hec.Dss` reads them: the `INST-VAL` flow rows of the reference benchmark `verification/data/hec-hms/rmc-verification/routing_verification_inputs.csv` (SHA-256 `dd298ec3...57da4e`), header lines kept, other rows dropped | |
| `hecdss-net-source-flow.csv` | the outflow of `Source-1` in the project's Muskingum run (`Flow Method: GAGE_FLOW`, `Flow Gage: Gage 1`), as `Hec.Dss` reads it from HEC-HMS's run file: the `muskingum` `//Source-1/FLOW/` rows of `routing_verification_results.csv` (SHA-256 `a0d4f765...290fe3`) | |

The two tables were extracted by the reference tool `verification/dotnet/HecDssCsv`
(`--routing-verification`), which reads DSS through HEC's .NET library; they are a second, independent
reading of HEC-HMS's records beside this package's `hecdss`.

What the tests show: `hecdss` reads the three gages as `Hec.Dss` does; given their values, the writer stores
records equal to HEC-HMS's in pathname, DSS blocks, data type, units, interval, times and every value bit for bit;
HEC-HMS releases the `INST-VAL` gage of a source element at each instant, from the run start (the control
specification's start) to its end; and `write_gage_file` reproduces both gage files byte for byte. HEC-HMS was not
run on a file the writers produced.
