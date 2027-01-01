// swift-tools-version: 6.0
import PackageDescription

// The app: the engine's client. The model families, the render, the checks against the reference implementations.
// macOS 27: the engine runs its programs through Core AI.
let package = Package(
    name: "Siliconed",
    platforms: [.macOS("27.0")],
    products: [
        .executable(name: "SiliconedApp", targets: ["SiliconedApp"]),
        .executable(name: "silicontrol", targets: ["Silicontrol"]),
        .executable(name: "silicheck", targets: ["Silicheck"]),
        // The app's engine, in a process of its own (`WorkerServer`): the app's renders and writer run there, under B,
        // and the app kills it past B. Its name is stable: Core AI files its compilations by process name.
        .executable(name: "silicore-worker", targets: ["SiliconedWorker"]),
    ],
    dependencies: [.package(name: "SiliCore", path: "../Engine")],
    targets: [
        // `Measurement`: the engine's process's footprint, read from the app (`EngineWorker`). `Pipelines`: each published
        // pipeline's data, traced by the private reader (`PublishedPipeline`); `Graphs`: the published modules' neutral
        // graphs, written by the same reader (`PublishedGraph`).
        .target(name: "SiliconedKit", dependencies: ["SiliCore", "Measurement"],
                resources: [.copy("Model/Pipelines"), .copy("Model/Graphs"), .copy("Model/Manifests"), .copy("Model/Restorers")]),
        // The app, `Siliconed.app`. The library is `SiliconedKit`. Its phrases are not a resource of the target: `tools/app.sh` compiles
        // them into the bundle, where `Text("…")` looks for them; under `swift run` the app speaks English.
        .executableTarget(name: "SiliconedApp", dependencies: ["SiliconedKit", "SilicontrolHelp", "Measurement"],
                          exclude: ["Localizable.xcstrings", "InfoPlist.xcstrings"]),
        // `silicontrol`, the running app's remote control: a pipe to its socket, system frameworks only.
        .executableTarget(name: "Silicontrol", dependencies: ["SilicontrolHelp", "Measurement"]),
        // What `silicontrol measure` reads: the app's footprint, swap-outs, pixels, power source. System calls only. And,
        // the lowest module, what every command line shares: its flags (`Flags.scan`), a size's syntax, hexadecimal, the bundle.
        .target(name: "Measurement", linkerSettings: [.linkedFramework("IOKit"), .linkedFramework("ImageIO")]),
        // The remote control's help, Foundation only: one text for `silicontrol help` and for the app's socket.
        .target(name: "SilicontrolHelp"),
        // `silicheck`: every stage of every model against the reference implementation's goldens. A development tool, not
        // in the app `tools/app.sh` assembles.
        .target(name: "Verification", dependencies: ["SiliconedKit", "SiliCore", "Measurement"]),
        .executableTarget(name: "Silicheck", dependencies: ["Verification"]),
        .executableTarget(name: "SiliconedWorker", dependencies: ["SiliconedKit"]),
        // The fast target: pure functions and small synthetic files, no map and no golden tensor.
        .testTarget(name: "SiliconedTests", dependencies: ["SiliconedKit", "SiliconedApp", "SilicontrolHelp", "Verification", "Measurement", "SiliCore"]),
    ]
)
