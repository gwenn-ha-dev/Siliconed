#!/bin/zsh
# **The app's phrases, in English and every language of `languages` below.** The catalog is
# `Sources/SiliconedApp/Localizable.xcstrings` (English source, one translation per language); this
# script keeps it up to date:
#
#   1. it compiles the app's files alone (3 s, against the already-built `Siliconed`
#      module) asking the compiler for the phrases they display — the keys of `Text`,
#      `Button`, `.help`, `String(localized:)`: exactly those the app will look up — and the
#      library's the same way (5 s), and the sentences each model's manifest says of it
#      (`blurb`, `presentation` and `workaround` in `Sources/SiliconedKit/Model/Manifests/*.json`, `FamilyPresentation`);
#   2. it synchronizes them into the catalog (`xcstringstool sync`) and removes those the code
#      no longer displays — only one version lives;
#   3. it fails, listing, language by language, every phrase with no translation;
#   4. it fails, listing every phrase whose typography is wrong for its language — only rules that
#      cannot fire on correct text:
#      fr  an ordinary space before `: ; ? !` or inside « » (U+00A0 before `:`, U+202F before
#          `; ? !` and inside « »), or a straight apostrophe ' (the French one is ’; JSON and code
#          quote with ");
#      de  « or » (German quotes „…“), or more straight " than the French value has (those quote
#          code, and the French keeps them too);
#      es  a space of any kind after « or before » (Spanish «…» are tight);
#      it  the same, or a straight apostrophe ' (the Italian one is ’);
#      ja  a quotation mark of another language (“ ” « » ‘ ’; the Japanese ones are 「」) or a
#          non-breaking space (U+00A0, U+202F): Japanese is set without spaces around its punctuation;
#      zh-Hans  a quotation mark of another language (« » ‘ ’ and the Japanese 「」), a non-breaking
#          space (U+00A0, U+202F), an ASCII , ; : ? ! right after a Han character, or a space beside
#          full-width punctuation (the Chinese ones are “ ” ， 。 ： ； ？ ！ 、 （ ）).
#
# `tools/app.sh` calls it before packaging the app, reads `languages` from here for the bundle's
# `CFBundleLocalizations`, then compiles the catalog into the bundle.
set -e
cd "${0:A:h}/.."
# The languages the app ships besides English, the source: one list, read by `tools/app.sh` too.
languages=(fr de es it ja zh-Hans)
catalog=Sources/SiliconedApp/Localizable.xcstrings
module=""
# The freshest build that has both modules the app imports.
for d in .build/out/Products/Release .build/out/Products/Debug .build/release/Modules .build/debug/Modules; do
  [[ -e $d/SiliconedKit.swiftmodule && -e $d/SilicontrolHelp.swiftmodule ]] || continue
  [[ -z $module || $d/SiliconedKit.swiftmodule -nt $module/SiliconedKit.swiftmodule ]] && module=$d
done
[[ -n $module ]] || { echo "translations: build the module first (swift build --product SiliconedApp)" >&2; exit 1 }

# The library is `package`, not `public`: the app's files see it only as members of the same package,
# so the compiler must be told the package's name — the one SwiftPM gives it, derived from the
# clone's folder, not from `Package.swift`: lowercased, every character that cannot be in an
# identifier turned into `_`, and `_` before a leading digit (`My-Clone.2` → `my_clone_2`).
package_name=${${PWD:t}:l}
package_name=${package_name//[^a-z0-9_]/_}
[[ $package_name == [0-9]* ]] && package_name=_$package_name

folder=.build/translations
rm -rf $folder && mkdir -p $folder
xcrun swiftc -c -wmo -Onone -parse-as-library -swift-version 6 -target arm64-apple-macosx27.0 \
  -I $module -F $module -module-name SiliconedApp -package-name $package_name -o $folder/app.o \
  -emit-localized-strings -emit-localized-strings-path $folder Sources/SiliconedApp/**/*.swift
# The families' sentences (`LocalizedStringResource` literals in the library), under their own folder: a library file
# and an app file may bear the same name.
mkdir -p $folder/library
# The library's `Bundle.module` is SwiftPM's, generated beside its build: this compile, for the phrases alone, gets a stand-in.
print 'import Foundation\nextension Foundation.Bundle { static let module = Bundle.main }' > $folder/module-bundle.swift
xcrun swiftc -c -wmo -Onone -parse-as-library -swift-version 6 -target arm64-apple-macosx27.0 -suppress-warnings \
  -I $module -F $module -module-name SiliconedKit -package-name $package_name -o $folder/library.o \
  -emit-localized-strings -emit-localized-strings-path $folder/library Sources/SiliconedKit/**/*.swift $folder/module-bundle.swift
# The manifests' sentences, written as the compiler writes a file's phrases (`.stringsdata`, JSON): one per manifest.
mkdir -p $folder/manifests
python3 -I - $folder/manifests Sources/SiliconedKit/Model/Manifests/*.json <<'PY'
import json, os, sys
folder, paths = sys.argv[1], sys.argv[2:]
for path in paths:
    m = json.load(open(path))
    p, w = m["presentation"], m.get("workaround") or {}
    said = [*(x["blurb"] for x in m["models"]), *p.get("summaries", {}).values(), *p.get("details", {}).values(), *p.get("licenseNotes", []),
            *p.get("sources", {}).values(), *([p["licenseName"]] if "licenseName" in p else []),
            *[w[k] for k in ("label", "note", "help") if k in w]]
    table = [{"comment": "", "key": s, "location": {"startingColumn": 1, "startingLine": 1}} for s in said]
    name = os.path.basename(path).removesuffix(".json")
    json.dump({"source": path, "tables": {"Localizable": table}, "version": 1}, open(f"{folder}/{name}.stringsdata", "w"), indent=2)
PY
data=()
for f in $folder/*.stringsdata $folder/library/*.stringsdata $folder/manifests/*.stringsdata; do data+=(--stringsdata $f); done
xcrun xcstringstool sync $catalog $data

python3 - "$catalog" $languages <<'PY'
import json, re, sys
path, languages = sys.argv[1], sys.argv[2:]
c = json.load(open(path))
stale = [k for k, v in c["strings"].items() if v.get("extractionState") == "stale"]
for k in stale:
    del c["strings"][k]
def translated(v, lang):
    unit = v.get("localizations", {}).get(lang)
    if not unit: return False
    if "stringUnit" in unit: return unit["stringUnit"].get("state") == "translated"
    return "variations" in unit
wanted = {k: v for k, v in c["strings"].items() if v.get("shouldTranslate", True) is not False}
missing = {lang: sorted(k for k, v in wanted.items() if not translated(v, lang)) for lang in languages}
json.dump(c, open(path, "w"), ensure_ascii=False, indent=2, sort_keys=True, separators=(",", " : "))
open(path, "a").write("\n")
n = len(c["strings"])
if stale: print(f"translations: {len(stale)} phrase(s) removed (the code no longer displays them)")
def values(node):
    """Every value of a language's entry, its plural and device variations included."""
    if isinstance(node, dict):
        if "stringUnit" in node: yield node["stringUnit"].get("value", "")
        for key, child in node.items():
            if key != "stringUnit": yield from values(child)
def french_quotes(v):
    return max((s.count('"') for s in values(v.get("localizations", {}).get("fr", {}))), default=0)
tight = re.compile(r"«\s|\s»")
untypeset = {
    "fr": (lambda s, v: re.search(r" [:;?!]|« | »|'", s),
           "an ordinary space before : ; ? ! or inside « », or a straight apostrophe"),
    "de": (lambda s, v: re.search(r"[«»]", s) or s.count('"') > french_quotes(v),
           "« » instead of „…“, or a straight \" the French value does not have"),
    "es": (lambda s, v: tight.search(s), "a space after « or before »"),
    "it": (lambda s, v: tight.search(s) or "'" in s,
           "a space after « or before », or a straight apostrophe"),
    "ja": (lambda s, v: re.search(r"[“”«»‘’\u00a0\u202f]", s),
           "a “ ” « » ‘ ’ quote (Japanese uses 「」) or a non-breaking space"),
    "zh-Hans": (lambda s, v: re.search(r"[«»‘’「」\u00a0\u202f]|[\u4e00-\u9fff][,;:?!]|"
                                      r" [，。：；？！、）”]|[（“] |[，。：；？！、] ", s),
                "a « » ‘ ’ 「」 quote or non-breaking space, an ASCII , ; : ? ! after a Han character, or a space beside full-width punctuation"),
}
wrong = {lang: sorted(s for k, v in c["strings"].items()
                      for s in values(v.get("localizations", {}).get(lang, {}))
                      if lang in untypeset and untypeset[lang][0](s, v))
         for lang in languages}
for lang in languages:
    if missing[lang]:
        print(f"translations: {len(missing[lang])} phrase(s) out of {n} with no {lang}:", file=sys.stderr)
        for k in missing[lang]: print(f"  {k!r}", file=sys.stderr)
for lang in languages:
    if wrong[lang]:
        print(f"translations: {len(wrong[lang])} {lang} phrase(s) with {untypeset[lang][1]}:", file=sys.stderr)
        for s in wrong[lang]: print(f"  {s!r}", file=sys.stderr)
if any(missing.values()) or any(wrong.values()):
    sys.exit(1)
print(f"translations: {n} phrases, all in English and {', '.join(languages)}")
PY
