plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

val qnnSdk = (project.findProperty("kidi.qnnSdk") as String?)
    ?: rootProject.file("../benchmarks/android/.cache/qairt/2.50.0.260828")
        .takeIf { it.isDirectory }?.absolutePath
val stageQnnRuntime = tasks.register<Sync>("stageQnnRuntime") {
    qnnSdk?.let { sdk ->
        from(file("$sdk/lib/aarch64-android")) {
            include("libQnnHtp.so", "libQnnHtpPrepare.so", "libQnnHtpV79Stub.so", "libQnnSystem.so")
        }
        from(file("$sdk/lib/hexagon-v79/unsigned")) {
            include("libQnnHtpV79Skel.so")
        }
    }
    into(layout.buildDirectory.dir("generated/qnnJniLibs/arm64-v8a"))
}

android {
    namespace = "ai.gowda.kidi"
    compileSdk = 36
    buildToolsVersion = "36.0.0"

    defaultConfig {
        applicationId = "ai.gowda.kidi"
        minSdk = 29
        targetSdk = 36
        versionCode = 3
        versionName = "0.1.3"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            abiFilters += "arm64-v8a"
        }
        externalNativeBuild {
            cmake {
                targets += "kidi_android"
                arguments += listOf(
                    "-DKIDI_BUILD_TESTS=OFF",
                    "-DKIDI_BUILD_INTEGRATION_TESTS=OFF",
                    "-DKIDI_BUILD_BENCHMARKS=OFF",
                    "-DKIDI_BUILD_PYTHON=OFF",
                    "-DBUILD_TESTING=OFF",
                    "-DKIDI_ENABLE_VULKAN=ON",
                    "-DKIDI_ENABLE_QNN=ON",
                )
                // QNN headers compile the backend; the matching runtime and first-use compiler are packaged below.
                if (qnnSdk != null) arguments += "-DKIDI_QNN_SDK=$qnnSdk"
            }
        }
    }

    buildTypes {
        debug {
            applicationIdSuffix = ".debug"
            versionNameSuffix = "-debug"
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
        create("developer") {
            initWith(getByName("release"))
            applicationIdSuffix = ".dev"
            versionNameSuffix = "-dev"
            signingConfig = signingConfigs.getByName("debug")
            matchingFallbacks += listOf("release")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildFeatures {
        compose = true
    }
    packaging.jniLibs.useLegacyPackaging = true
    packaging.jniLibs.keepDebugSymbols += "**/libQnnHtpV79Skel.so"
    sourceSets.getByName("main").res.srcDir(layout.buildDirectory.dir("generated/visionNotices"))
    sourceSets.getByName("main").assets.srcDir(layout.buildDirectory.dir("generated/legalDocuments"))
    sourceSets.getByName("main").assets.srcDir(layout.buildDirectory.dir("generated/webAssets"))
    sourceSets.getByName("main").jniLibs.srcDir(layout.buildDirectory.dir("generated/qnnJniLibs"))
    ndkVersion = "28.0.13004108"
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.31.6"
        }
    }
}

tasks.named("preBuild").configure { dependsOn(stageQnnRuntime) }

dependencies {
    implementation("androidx.activity:activity-ktx:1.10.1")
    implementation(platform("androidx.compose:compose-bom:2025.04.01"))
    implementation("androidx.compose.runtime:runtime")
    implementation("androidx.webkit:webkit:1.13.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
    "developerImplementation"("com.squareup.okhttp3:okhttp:4.12.0")
    "developerImplementation"("androidx.activity:activity-compose:1.10.1")
    "developerImplementation"("androidx.compose.material3:material3")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
    testImplementation("com.squareup.okhttp3:mockwebserver:4.12.0")
    testImplementation("com.squareup.okhttp3:okhttp-tls:4.12.0")
    testImplementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.10.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.6.1")
    androidTestImplementation("androidx.test.uiautomator:uiautomator:2.3.0")
}

val visionNotices by tasks.registering(Sync::class) {
    into(layout.buildDirectory.dir("generated/visionNotices/raw"))
    val notices = mapOf(
        "LICENSE" to "vision_tahoma_license.txt",
        "NOTICES.md" to "vision_notices.txt",
        "libs/pigzpp/LICENSE" to "vision_pigzpp_license.txt",
        "libs/pigzpp/third_party/zlib-ng/LICENSE.md" to "vision_zlib_ng_license.txt",
        "libs/pigzpp/third_party/zopfli/COPYING" to "vision_zopfli_license.txt",
        "libs/libjpeg-turbo/LICENSE.md" to "vision_jpeg_license.txt",
        "libs/libjpeg-turbo/README.ijg" to "vision_ijg_license.txt",
    )
    notices.forEach { (source, target) ->
        from(rootProject.file("../kidi-libs/tahoma-vision/$source")) { rename { target } }
    }
    from(rootProject.file("../kidi/checkpoint/ggml/LICENSE")) { rename { "ggml_license.txt" } }
    from(rootProject.file("../kidi-libs/PYTORCH_LICENSE.txt")) { rename { "pytorch_license.txt" } }
    from(rootProject.file("../kidi-libs/SLEEF_LICENSE.txt")) { rename { "sleef_license.txt" } }
}
val legalDocuments by tasks.registering(Sync::class) {
    from(rootProject.file("PRIVACY.md"), rootProject.file("TERMS.md"))
    into(layout.buildDirectory.dir("generated/legalDocuments/legal"))
}

val sharedWebFiles = rootProject.file("../kidi-ui/ui/assets.txt").readLines()
    .map(String::trim).filter(String::isNotEmpty)
val androidWebMappings = rootProject.file("assets.txt").readLines()
    .map(String::trim).filter(String::isNotEmpty).associate { line ->
        val fields = line.split('\t')
        require(fields.size == 2) { "Invalid android/assets.txt entry: $line" }
        fields[0].removePrefix("/") to fields[1]
    }
val webDestinations = sharedWebFiles + androidWebMappings.keys
require(webDestinations.size == webDestinations.toSet().size) { "Duplicate Android web asset destination" }

val prepareWebLibraries by tasks.registering(Exec::class) {
    workingDir(rootProject.file(".."))
    commandLine("node", "kidi-ui/tools/prepare-libs.mjs")
    inputs.files(rootProject.file("../kidi-ui/package.json"), rootProject.file("../kidi-ui/package-lock.json"),
        rootProject.file("../kidi-ui/tools/prepare-libs.mjs"))
    outputs.file(rootProject.file("../kidi-ui/libs/.stamp"))
    outputs.files(androidWebMappings.values.filter { it.startsWith("kidi-ui/libs/mermaid/") }
        .map { rootProject.file("../$it") })
}

val webAssets by tasks.registering(Sync::class) {
    dependsOn(prepareWebLibraries)
    into(layout.buildDirectory.dir("generated/webAssets"))
    sharedWebFiles.forEach { relative ->
        from(rootProject.file("../kidi-ui/ui/$relative")) {
            into(relative.substringBeforeLast('/', ""))
            rename { relative.substringAfterLast('/') }
        }
    }
    androidWebMappings.forEach { (relative, source) ->
        from(rootProject.file("../$source")) {
            into(relative.substringBeforeLast('/', ""))
            rename { relative.substringAfterLast('/') }
        }
    }
}

tasks.named("preBuild") { dependsOn(visionNotices, legalDocuments, webAssets) }