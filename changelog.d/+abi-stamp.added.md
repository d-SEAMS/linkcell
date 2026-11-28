Add an ABI stamp, an operations table, and a capability query to the C ABI, for a host that loads the library at run time.
`linkcell.h` defines `LC_ABI_MAJOR`, `LC_ABI_MINOR`, and `LC_ABI_LAYOUT_REVISION`; `lc_abi_stamp` writes the library's through a pointer, and `lc_abi_compatible` says whether the library serves a host compiled against a given stamp, by major and layout revision.
`lc_row_ops_get` fills a size-prefixed `lc_row_ops` with the row-grid operations as function pointers, a null member being an operation the library lacks, so a host resolves three symbols by name and takes the rest from the table; the library exports no other row-grid symbol.
The `capabilities` operation fills a size-prefixed `lc_caps` with the behaviours a null member cannot express, and a call that needs one the library lacks returns `LC_STATUS_UNSUPPORTED`.
The frozen layouts (`lc_row`, `lc_row_cursor`, `lc_cell`, `lc_abi`) are asserted in the header at compile time.
The C++ header adds `header_abi`, `library_abi`, `abi_compatible`, and `capabilities`.
Meson provides `linkcell-headers`, the include directory with nothing to link, and `packaging/linkcell-headers/` is the overlay for a wrap that needs no Rust toolchain; an installed CMake package provides `linkcell::headers`.
