pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "VisionBeat"

include(":core:signcore")   // pure Kotlin: features, windows, decoder, labels (mirrors ml/)
include(":core:hal")        // hardware layer: camera, lens display, audio routing, wake
include(":core:vision")     // MediaPipe hand tracking + LiteRT sign classifier + engine
include(":core:speech")     // text-to-speech and speech-to-text (en / te / hi)
include(":core:cloud")      // VisionBeat cloud API client
include(":app")             // VisionBeat glasses app
include(":recorder")        // dataset recorder app
