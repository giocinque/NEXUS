// NEXUS GPU simulator - PC to source-line attribution (D32)
#include "source_map.h"

#include <cstdlib>
#include <fstream>

namespace nexus {

//
// The kernel build writes a `.lines` file next to each binary: one line per
// instruction, three tab-separated columns:
//     0x80000078 <TAB> sum-nobar-yes.c:9 <TAB> s[tid] = acc;
// Here it is read into a hash table keyed by PC, so any message about an
// instruction can add the line of C it came from. The table only decorates
// messages; the simulator never needs it to run (D32).

// Read the table. Returns false if the file is missing or empty (then
// messages just show PCs).
bool SourceMap::load(const std::string& path) {
  std::ifstream f(path);
  if (!f) return false;
  std::string row;
  while (std::getline(f, row)) {
    size_t t1 = row.find('\t');
    size_t t2 = t1 == std::string::npos ? t1 : row.find('\t', t1 + 1);
    if (t2 == std::string::npos) continue;
    uint32_t pc = uint32_t(std::strtoul(row.substr(0, t1).c_str(), nullptr, 0));
    lines_[pc] = {row.substr(t1 + 1, t2 - t1 - 1), row.substr(t2 + 1)};
  }
  return !lines_.empty();
}

// "file.c:9  source text" for this PC, or "" if unknown.
std::string SourceMap::at(uint32_t pc) const {
  auto it = lines_.find(pc);
  if (it == lines_.end()) return "";
  return it->second.loc + "  " + it->second.text;
}

// " (file.c:9: source text)", for appending to an existing message.
std::string SourceMap::suffix(uint32_t pc) const {
  auto it = lines_.find(pc);
  if (it == lines_.end()) return "";
  return " (" + it->second.loc + ": " + it->second.text + ")";
}

} // namespace nexus
