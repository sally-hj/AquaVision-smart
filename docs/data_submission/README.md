# AquaVision Smart | Generated data handover

The derived TrashCan Instance release contains 28,848 PNGs. The verification established 124 batches, zero missing batches, zero corrupt images, zero changed annotations and zero geometry changes. The 12 grouped ZIPs sum to 7,176,746,137 bytes (7.177 GB). Original frames and checkpoints are kept separately.

| Condition | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Classic | 5,048 | 1,082 | 1,082 | 7,212 |
| V1 | 5,048 | 1,082 | 1,082 | 7,212 |
| V2 | 5,048 | 1,082 | 1,082 | 7,212 |
| V3 | 5,048 | 1,082 | 1,082 | 7,212 |

The grouped archives are organized as condition/split. Each contains an index.json and the constituent batch ZIPs. Every batch includes an image manifest, native PNGs and labels. An image and its label share the same stem and partition. Native frames are 480 × 270 or 480 × 360. The 14-class mapping is shared between Original and the four transforms.

Gray World plus Lab CLAHE is training-free. V1 is the reference CycleGAN; V2 adds the contour loss; V3 adds the weak global color regularizer. The generators were trained on UIEB from scratch and then used at native TrashCan resolution with mirror padding cropped after generation. Full settings, the label mapping and file-level verification are provided in the local handover ZIP. The generation used commit b2adf490e7b9923d8a03b09940f0b217f0e6f4f1 and plan SHA-256 84d8b81d10fdf3865dafbf632da178560a2ba923f22d51f242783db74a2c5d0f.

## Verification and extraction

1. Acquire the matching method/split archives from the project owners under the authorized academic handover.
2. Check the SHA-256 from archive-sha256.csv in the metadata pack with shasum -a 256 on macOS. Expand each grouped ZIP into its own directory. Compare constituent batch SHA-256 values against its index.
3. Use the repository's [generation workflow](../phases/phase_04.md) for full verification, and [YOLO P2 assembly instructions](../phases/phase_05c.md) to obtain images/train, images/val, images/test and corresponding labels directories. The data YAML must use the supplied class order. Retain manifest IDs and checkpoints' provenance with the handover.

## Sources, licenses and access

- [UIEB source and terms](https://li-chongyi.github.io/proj_benchmark.html). The project page limits the dataset to academic use and forbids redistribution. Use the source link for access. The team keeps image-bearing review sheets private and confirms permitted review before sharing them.
- [TrashCan publication](https://arxiv.org/abs/2007.08097) and [University of Minnesota distribution](https://conservancy.umn.edu/handle/11299/214865). Attribute Hong, Fulton, Sattar and JAMSTEC. Check the accompanying distribution terms before sharing source frames or derivatives. The notice was inaccessible through the final web check, so a public redistribution permission is unconfirmed.
- [Upstream CycleGAN terms](../../third_party/cyclegan/LICENSE) and [Ultralytics license](https://github.com/ultralytics/ultralytics/blob/v8.3.228/LICENSE). Preserve the attribution for code reuse and review the applicable checkpoint terms before any redistribution. The project does not relicense the source data, its derivatives or third-party weights.

## Academic transfer under the current quota

The 12 actual archive sizes and checksums were independently rechecked against the production inventory.

| Transfer folder | Methods | ZIP files | Bytes |
|---|---|---:|---:|
| Primary Drive, restricted | Classic, V1 and V2 | 9 | 5,273,391,076 |
| Second Drive owner or EMSI shared drive, restricted | V3 | 3 | 1,903,355,061 |
| Total | All four | 12 | 7,176,746,137 |

With authorization to share the derived images, give the instructor Reader access to both folders. Upload the metadata pack and this guide with the first folder. The second account must upload and own its three archives, or use a school shared drive with sufficient quota. This strategy provides all images and leaves room on the primary Drive. Verify both folders with a reader account. [Drive file ownership](https://support.google.com/drive/answer/2494892) · [Shared drives](https://support.google.com/a/users/answer/9310154)

If the instructor accepts Kaggle, invite the instructor as a viewer of the four existing private condition datasets. Check that they provide all three splits, add the ZIP metadata and supply the four dataset links. Dataset access is granted separately from notebook access. [Kaggle private datasets and collaborators](https://www.kaggle.com/docs/datasets)

The numeric results and metadata describe the images; the actual images are in the 12 grouped archives. Confirm academic transfer of derived TrashCan pixels under the source terms before enabling either arrangement. Keep source images and weights in controlled storage.

## Local academic submission

The final private UIEB export has 900 verified RGB PNGs at 128 × 128, with the same 150 identifiers across Original, Reference, Classic and V1–V3. Six hundred are restored outputs. Together with the TrashCan artifacts described above, the release has 29,448 restored images. The package includes the official PNG manifest and delivery mapping. See the [local handover record](../phases/phase_06.md).
