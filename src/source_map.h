// NEXUS GPU simulator - PC to source-line attribution (D32)
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>

namespace nexus {

// Maps instruction addresses to the C source line they came from, read from
// the `.lines` table the kernel build writes next to each binary:
//   0x80000078<TAB>sum-nobar-yes.c:9<TAB>s[tid] = acc;
// Reports then name a line of C instead of only a PC. Without a table,
// reports are unchanged.
class SourceMap {
public:
  // Returns false (and stays empty) if the file does not exist.
  bool load(const std::string& path);
  bool empty() const { return lines_.empty(); }

  // "sum-nobar-yes.c:9  s[tid] = acc;" or "" when the PC is unknown.
  std::string at(uint32_t pc) const;
  // " (sum-nobar-yes.c:9: s[tid] = acc;)" or "" - for appending after a PC.
  std::string suffix(uint32_t pc) const;
  // The two parts separately ("sum-nobar-yes.c:9", "s[tid] = acc;"), "" if unknown.
  std::string loc(uint32_t pc) const  { auto it = lines_.find(pc); return it == lines_.end() ? "" : it->second.loc; }
  std::string text(uint32_t pc) const { auto it = lines_.find(pc); return it == lines_.end() ? "" : it->second.text; }

private:
  struct Line { std::string loc, text; };
  std::unordered_map<uint32_t, Line> lines_;
};

} // namespace nexus
