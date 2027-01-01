import Foundation
import Verification

// `silicheck` — every stage of every model checked against the reference implementation's goldens (`silicheck list`). A
// development tool, built from the repository, never shipped in the app. The models are the library's
// (`Library.processWide`: `SILICONED_ROOT`, else the app's), installed by the app or by `silicontrol install`.
setvbuf(stdout, nil, _IONBF, 0)
exit(await CheckCommand.main(Array(CommandLine.arguments.dropFirst())))
