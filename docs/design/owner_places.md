# The owner's places

Places on the generated worlds that the owner has chosen for something to be built later. Each entry gives the body, the
place in the body's own frame (a unit direction from the body's centre; latitude `asin(z)` and longitude `atan2(y, x)` in
that frame, the convention of every stand file), the 8 km lattice nodes, the landscape there in the world it was chosen
on, and the camera that showed it.

## The future spaceport: the valley between two mountains (chosen 2026-11-15)

The owner, on seeing the basin stand's high view: *"Can you please save the position of this place with two mountains? I'd
like to build the spaceport in the future there."*

- **Body:** the home planet, `Planet(4030111653607004909)` (radius 6 342 km; sea level 3 656 m on the ladder in the world
  it was chosen on).
- **The site (the valley's centre, the view's target):** latitude −18.860°, longitude −93.150°; direction
  `[-0.051998, -0.944881, -0.323258]`; 8 km node 4864565 = face NegY (565, 352); 128 m tile NegY (70, 44).
- **The two mountains**, each about 16 km from the valley's axis and 8 km west of the site:
  - north: latitude −18.715°, longitude −93.226°, node NegY (564, 354), 2 292 m over the sea on the 8 km rows;
  - south: latitude −19.005°, longitude −93.226°, node NegY (564, 350), 2 266 m over the sea.
- **The landscape:** a valley floor 21–129 m over the sea running east–west along the node row j = 352, opening onto the
  sea about 16 km east of the site (latitude −18.860°, longitude −92.997°); ridges to 2.4 km rise south of the south
  mountain. The 8 km rows' heights over the sea (m; north at the top, east to the right; `~` under the sea):

```
  j \ i     559    560    561    562    563    564    565    566    567    568    569    570    571
    358     290    546   1281    140    118     97   1406    306     87   -277~  -642~  -994~ -1321~
    357     247    208    169    339    722   1158     67     32     30   -332~  -692~ -1039~ -1364~
    356     868    784    831    666   1050   1430    799    283    -16~  -378~  -737~ -1079~ -1398~
    355    1742   1395    775   1136   1577   1624    585    211    -56~  -425~  -785~ -1125~ -1439~
    354    1302    539    505    781   1322   2292    398    200    -86~  -459~  -821~ -1160~ -1471~
    353     898    430    246    550    678   2144    462    234   -103~  -471~  -832~ -1168~ -1475~
    352    1130    129    112     95     79     63     35     21   -118~  -477~  -835~ -1168~ -1468~
    351     152    328    365    451    811   2189    435    207   -126~  -473~  -823~ -1149~ -1441~
    350     225    511    703    906   1360   2266    407    183   -132~  -461~  -793~ -1107~ -1391~
    349     302    494    877   1231   1811   2002    315    158   -140~  -454~  -772~ -1076~ -1349~
    348     578    532    895   1448   1956   1853    300    140   -143~  -452~  -766~ -1059~ -1320~
    347     912    989   1448   2209   2174   1428    288    130   -136~  -441~  -750~ -1029~ -1273~
    346    1635   1620   2133   2434   2453   1585    258    133   -116~  -412~  -708~  -966~ -1191~
```
- **The camera that showed it** (the mountain renders, `m1034_10km`, account 1247 of that set): eye
  `[-300435.97, -6006407.22, -2054880.26]` m in the body frame, 10 km over the crag's ground and 30 km back over the sea,
  facing west up the valley (quaternion xyzw `[0.706956, -0.242675, 0.664160, 0.014624]`); the B212 mountain stand 1034
  (the basin, −33 m) is its foot. The picture is on the owner's renders page under "Mountains as a player sees them today",
  the basin at 10 km.
- **World it was chosen on:** today's stored world (generator 29, the slot-8 stores as of 2026-11-15).

**Before building here:** the world move (generator 30) solves the 8 km world again with new laws, and the valley's
straight run along one row of nodes is the kind of lattice line the 8 km routing is still being cured of (B58, B82). The
place stays where it is, but the two mountains and the valley may change shape or move by a node or more. Read this place
again on the moved world (its nodes' heights and a render from the same camera) before anything is placed.
