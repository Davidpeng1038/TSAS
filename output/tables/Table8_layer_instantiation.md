**Table 8. Instantiation of the four DMVA layers for GeoAI tasks not tested in this study.**

| Layer (Figure 2)                                | Air-quality mapping                                                      | Crop-yield prediction                                       | Satellite poverty mapping [71]                    |
|:------------------------------------------------|:-------------------------------------------------------------------------|:------------------------------------------------------------|:--------------------------------------------------|
| Spatial Data Layer: unit; labels                | City or monitoring region; monitor readings                              | County or agro-ecological zone; harvest or crop-cut yields  | District or village; household-survey consumption |
| Validation Engine: plausible level-shift source | Local emission sources, topography, monitor siting                       | Management, soils, varieties                                | Regional price levels, survey design              |
| Decision Engine: probe labels; τ basis          | Short campaign with reference or low-cost monitors; regulatory tolerance | One season of local yields; insurance or planning tolerance | Small targeted survey; targeting-error tolerance  |
| Monitoring and Adaptation: drift source         | Seasonal regimes, new emission sources                                   | Climate anomalies                                           | Economic shocks                                   |

Note. The housing (Section 3.7) and state-panel (Section 4.8) instantiations were evaluated in this study; the columns here describe how the same algorithm would be instantiated and are hypotheses to be tested.
