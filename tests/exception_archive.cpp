// The static archive that cargo builds with the feature `cpp` is the only
// linkcell file of this link: the search and linkcell::Error come from it.

#include "linkcell.hpp"

#include <cstdio>
#include <exception>

int main() {
  const linkcell::Cell box = linkcell::Cell::ortho(10.0, 10.0, 10.0);
  const double xyz[] = {0.2, 0.0, 0.0, 9.4, 0.0, 0.0};
  const linkcell::Neighbours nn = linkcell::knearest(xyz, 2, box, 1);
  if (nn.neighbour(0, 0) != 1 || nn.neighbour(1, 0) != 0) {
    std::fprintf(stderr, "wrong neighbours\n");
    return 1;
  }
  linkcell::RowQuery query;
  query.cutoff = -1.0;
  try {
    const linkcell::RowGrid grid(xyz, 2, box, query);
  } catch (const linkcell::Error &err) {
    if (err.status() != LC_STATUS_BAD_CUTOFF) {
      std::fprintf(stderr, "linkcell::Error status %d\n", err.status());
      return 1;
    }
    return 0;
  } catch (const std::exception &err) {
    std::fprintf(stderr, "caught std::exception, not linkcell::Error: %s\n",
                 err.what());
    return 1;
  }
  std::fprintf(stderr, "a negative cutoff threw nothing\n");
  return 1;
}
