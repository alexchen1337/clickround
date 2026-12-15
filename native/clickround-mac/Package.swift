// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "clickround-mac",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "ClickroundCore",
            targets: ["ClickroundCore"]
        ),
        .executable(
            name: "clickround-mac",
            targets: ["clickround-mac"]
        ),
    ],
    targets: [
        .target(
            name: "CClickroundShims"
        ),
        .target(
            name: "ClickroundCore",
            dependencies: ["CClickroundShims"]
        ),
        .executableTarget(
            name: "clickround-mac",
            dependencies: ["ClickroundCore"]
        ),
        .testTarget(
            name: "ClickroundCoreTests",
            dependencies: ["ClickroundCore"]
        ),
    ]
)
