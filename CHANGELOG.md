# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com); versioning is semver.

## [Unreleased]

## [0.1.0]

### Added
- MCP client wrapper over stdio and SSE with timeouts, retries, and structured errors.
- Schema normalization to `ToolSpec`, covering enums, formats, anyOf/oneOf unions, nullable
  list types, deep nesting, and arrays of objects.
- The description/eval firewall as a type (`ToolSpecNoDesc`) plus the two tests that defend it.
- Versioned, sha256-hashed prompt artifacts loaded by name.
- Golden fixture server with deliberately messy schemas, used as a permanent CI regression test.
