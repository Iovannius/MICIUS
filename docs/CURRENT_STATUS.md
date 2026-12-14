# Current status: v0.7.4

The source release packages the WP5 accepted direct Q4_K/Q6_K consumer and the WP6 accepted default integration. Fresh strict INT8 builds select DIRECT; F64 and CUSTOM retain REFERENCE. v0.7.3 remains the frozen previous release.

WP5 bounded acceptance and WP6 integration acceptance are complete. Final packaging keeps every arithmetic source and public header identical to WP6. Public runtime ABI is 0x00060003; conservative source/build snapshot identity changes with the final version metadata. Existing snapshots require their original matching build.

See [release notes](RELEASE_0_7_4.md), [direct contract](QK_DIRECT.md) and [build instructions](BUILD_AND_CONFIGURATION.md). External delivery records qualify the actual source/SDK ZIPs using synthetic inputs. Git integration and publication are user operations, not claimed by the package.

Joint calibration, new public ABI, Q8_PANEL promotion and broader model/quality claims are deferred. Historical documents retain the conclusions and defaults of their own dates.
