# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.17.0](https://github.com/martinjrobins/diffsl/compare/v0.16.0...v0.17.0) - 2026-12-30

### Added

- [**breaking**] support non-contiguous host vectors for compiler ([#169](https://github.com/martinjrobins/diffsl/pull/169))

### Fixed

- PTX always uses sm_70 ([#171](https://github.com/martinjrobins/diffsl/pull/171))

### Other

- inline lanes always ([#173](https://github.com/martinjrobins/diffsl/pull/173))

## [0.16.0](https://github.com/martinjrobins/diffsl/compare/v0.15.0...v0.16.0) - 2026-12-30

### Added

- *(interp1d)* allow y to be input and time varying ([#165](https://github.com/martinjrobins/diffsl/pull/165))

### Fixed

- broadcast_to_shape_at with scalar expressions ([#166](https://github.com/martinjrobins/diffsl/pull/166))

## [0.15.0](https://github.com/martinjrobins/diffsl/compare/v0.14.0...v0.15.0) - 2026-12-29

### Added

- second order support for threading and cuda ([#162](https://github.com/martinjrobins/diffsl/pull/162))
- batching and cuda api ([#159](https://github.com/martinjrobins/diffsl/pull/159))
- dependency graph for efficient barriers ([#158](https://github.com/martinjrobins/diffsl/pull/158))

### Other

- move compiler execution tests to integration and add cuda ([#160](https://github.com/martinjrobins/diffsl/pull/160))
