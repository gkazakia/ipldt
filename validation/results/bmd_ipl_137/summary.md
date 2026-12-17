# Tb.BMD and Ct.BMD: ipldt 1.0.2 against the IPL density command

137 scans; every region of every scan equal (the voxel count, and the mean density to the four decimals IPL prints): 137/137; failures: 0.  Presets (those of the main validation): tibia 78, radius 59.

| Region | Scans | Voxel count equal | BMD equal (4 decimals) | Largest difference (mgHA/cm3) |
|---|---|---|---|---|
| Tb_raw | 137 | 137 | 137 | 0.000049 |
| Ct_raw | 137 | 137 | 137 | 0.000049 |
| Tb_rendered | 137 | 137 | 137 | 0.000049 |
| Ct_rendered | 137 | 137 | 137 | 0.000049 |

Tb_raw / Ct_raw: the compartment masks (bmd.masks raw, the default since ipldt 1.0.2: the regions of IPL's own Tb.BMD and Ct.BMD); Tb_rendered / Ct_rendered: the rendered compartment contours (bmd.masks rendered, the default before).  The largest difference is that of the unrounded ipldt value from the four-decimal IPL value.

ORMIR-XCT bmd_masked (bmd.method ormir, every release before ipldt 1.0.2) in the same regions:

- Tb_raw: minus IPL, mean +0.0330, largest 0.2052 mgHA/cm3; equal to IPL at one decimal on 58/137
- Ct_raw: minus IPL, mean -0.0940, largest 0.1899 mgHA/cm3; equal to IPL at one decimal on 36/137
- Tb_rendered: minus IPL, mean +0.0401, largest 0.1825 mgHA/cm3; equal to IPL at one decimal on 60/137
- Ct_rendered: minus IPL, mean -0.0909, largest 0.1926 mgHA/cm3; equal to IPL at one decimal on 35/137

| Group | Scans | All four regions equal |
|---|---|---|
| Diaphyseal/BMAT | 1 | 1 |
| Diaphyseal/CKD | 17 | 17 |
| Diaphyseal/REPRO | 40 | 40 |
| Distal/CKD | 18 | 18 |
| Distal/REPRO | 40 | 40 |
| patella | 21 | 21 |
