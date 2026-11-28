# Load linkcell at run time

A host can compile against the linkcell headers alone and take the shared library when it runs.
It then needs a C compiler and no Rust toolchain, and the same host binary runs with any library that serves its header.

## Headers only

`linkcell-headers` is the include directory and nothing to link.
A build of linkcell provides it next to `linkcell`.
A host that builds no Rust takes it from a wrap that lays `packaging/linkcell-headers/meson.build` over the linkcell sources, so configuring the subproject never looks for cargo.

`subprojects/linkcell-headers.wrap`, with `packaging/linkcell-headers/meson.build` copied to `subprojects/packagefiles/linkcell-headers/meson.build`:

```
[wrap-git]
directory = linkcell-headers
url = https://github.com/d-SEAMS/linkcell.git
revision = v0.6.0
depth = 1
patch_directory = linkcell-headers

[provide]
dependency_names = linkcell-headers
```

```meson
project('host', 'c', default_options: ['c_std=c11'])
linkcell_headers = dependency('linkcell-headers')
cc = meson.get_compiler('c')
executable('host', 'host.c',
  dependencies: [linkcell_headers, cc.find_library('dl', required: false)])
```

An installed linkcell gives CMake the same thing as `linkcell::headers`.

`scripts/check-headers-only.sh <liblinkcell>` builds `tests/row_grid.c` this way with no cargo and no rustc on `PATH`, and runs it against the library.

## Check the ABI, then resolve

`linkcell.h` names the ABI it declares in `LC_ABI_MAJOR`, `LC_ABI_MINOR`, and `LC_ABI_LAYOUT_REVISION`.
The library writes its own through `lc_abi_stamp`, and `lc_abi_compatible` says whether it serves a host compiled against a given stamp: the same major and the same layout revision.
Resolve those two symbols first.

```c
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include "linkcell.h"

void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
int32_t (*stamp)(lc_abi *) = (int32_t (*)(lc_abi *))dlsym(lib, "lc_abi_stamp");
int32_t (*compatible)(const lc_abi *) =
    (int32_t (*)(const lc_abi *))dlsym(lib, "lc_abi_compatible");
lc_abi header;
memset(&header, 0, sizeof header);
header.size = sizeof header;
header.major = LC_ABI_MAJOR;
header.minor = LC_ABI_MINOR;
header.layout_revision = LC_ABI_LAYOUT_REVISION;
lc_abi loaded;
loaded.size = sizeof loaded;
stamp(&loaded);
printf("abi library=linkcell header=%u.%u.%u loaded=%u.%u.%u status=%s\n",
       header.major, header.minor, header.layout_revision,
       loaded.major, loaded.minor, loaded.layout_revision,
       compatible(&header) == 1 ? "verified" : "mismatch");
```

A library that lacks either symbol, or returns 0, is not used.
The minor is printed and not compared.

## Take the operations from the table

`lc_row_ops_get` is the third and last symbol such a host resolves by name.
It fills an `lc_row_ops` whose first member is the size the host compiled, with one function pointer per row-grid operation.
The library exports no row-grid symbol besides these three.

```c
int32_t (*ops_get)(lc_row_ops *) =
    (int32_t (*)(lc_row_ops *))dlsym(lib, "lc_row_ops_get");
lc_row_ops ops;
ops.size = sizeof ops;
if (ops_get(&ops) != LC_STATUS_OK || ops.build == NULL || ops.rows == NULL) {
    /* this library cannot serve the host: report it and stop */
}
```

The library zeroes the bytes the host declared before it writes, so a null member is an operation the library does not have.
A host checks the members it needs when it is set up, and reports a missing one then, before any search.
`ops.build_request` is null in a library built without the `request` feature.

`ops.capabilities` fills an `lc_caps`, also size-prefixed, for the behaviours that are not an operation: whether a visitor can stop the walk, whether open axes are accepted, whether a closed boundary is kept on a periodic cell.
A build that needs one the library reports as 0 returns `LC_STATUS_UNSUPPORTED`.

## Build, read, and act on the code

```c
lc_row_build args;
memset(&args, 0, sizeof args);
args.size = sizeof args;
args.boundary = LC_BOUNDARY_STRICT;
args.xyz = xyz;
args.n = n;
args.cell = &cell;
args.cutoff = 3.5;
args.periodic[0] = args.periodic[1] = args.periodic[2] = 1;
lc_row_grid *grid = NULL;
const int32_t status = ops.build(&args, &grid);
if (status == LC_STATUS_TOO_MANY_CELLS || status == LC_STATUS_OVERFLOW) {
    /* a valid geometry this library cannot bin: take every pair */
} else if (status != LC_STATUS_OK) {
    fprintf(stderr, "linkcell: %s\n", ops.last_error());
}
```

A host decides on the status and shows the message to a person.
`ops.rows` visits a range of points through a callback, and `ops.cursor` with `ops.fill` reads the same entries a buffer at a time.
`ops.free` releases the grid.

`tests/row_grid.c` is a complete host of this kind.
It takes the library path from its first argument or from `LINKCELL_LIBRARY`.
