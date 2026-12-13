import java.io.File

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val gstAndroidRoot: String? =
    ((findProperty("gstAndroidRoot") as String?) ?: System.getenv("GSTREAMER_ROOT_ANDROID"))
        ?.takeIf { it.isNotBlank() }
val gstBuildEnabled: Boolean = gstAndroidRoot?.let {
    File(it, "arm64/share/gst-android/ndk-build/gstreamer-1.0.mk").isFile &&
        File(it, "armv7/share/gst-android/ndk-build/gstreamer-1.0.mk").isFile
} ?: false

if (!gstBuildEnabled) {
    logger.lifecycle("TaffCam: GSTREAMER_ROOT_ANDROID not found; skipping native libtaff_gst_rtc build.")
}

// Release signing comes from Gradle properties or the environment. The APK stays unsigned without all four.
fun signingValue(name: String): String? =
    providers.gradleProperty(name).orElse(providers.environmentVariable(name)).orNull?.takeIf { it.isNotBlank() }
val releaseKeystoreFile = signingValue("TAFFCAM_KEYSTORE_FILE")
val releaseKeystorePassword = signingValue("TAFFCAM_KEYSTORE_PASSWORD")
val releaseKeyAlias = signingValue("TAFFCAM_KEY_ALIAS")
val releaseKeyPassword = signingValue("TAFFCAM_KEY_PASSWORD")

dependencies {
    implementation("androidx.core:core:1.15.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
}

android {
    namespace = "com.tafftracker.taffcam"
    compileSdk = 35
    if (gstBuildEnabled) {
        ndkVersion = "25.2.9519653"
    }

    defaultConfig {
        applicationId = "com.tafftracker.taffcam"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"

        if (gstBuildEnabled) {
            ndk {
                abiFilters += listOf("arm64-v8a", "armeabi-v7a")
            }
        }
    }

    if (gstBuildEnabled) {
        sourceSets.getByName("main") {
            java.srcDir(layout.buildDirectory.dir("gst-ndk/java"))
            jniLibs.srcDir(layout.buildDirectory.dir("gst-ndk/libs"))
            assets.srcDir(layout.buildDirectory.dir("gst-ndk/assets"))
        }
    }

    if (releaseKeystoreFile != null && releaseKeystorePassword != null &&
        releaseKeyAlias != null && releaseKeyPassword != null
    ) {
        signingConfigs.create("release") {
            storeFile = file(releaseKeystoreFile)
            storePassword = releaseKeystorePassword
            keyAlias = releaseKeyAlias
            keyPassword = releaseKeyPassword
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = signingConfigs.findByName("release")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    testOptions {
        unitTests.all {
            it.systemProperty("taffcam.vectors", rootProject.file("test-vectors.properties").absolutePath)
        }
    }
}

if (gstBuildEnabled) {
    val buildGstNative = tasks.register<Exec>("buildGstNative") {
        group = "build"
        description = "Builds libgstreamer_android.so and libtaff_gst_rtc.so for arm64-v8a and armeabi-v7a."
        workingDir = projectDir

        inputs.dir("src/main/jni")
        inputs.property("gstAndroidRoot", gstAndroidRoot!!)
        outputs.dir(layout.buildDirectory.dir("gst-ndk/libs"))
        outputs.dir(layout.buildDirectory.dir("gst-ndk/java"))

        val isWindows = System.getProperty("os.name").lowercase().contains("win")
        val ndkBinName = if (isWindows) "ndk-build.cmd" else "ndk-build"
        val sdkRoot = System.getenv("ANDROID_HOME")
            ?: System.getenv("ANDROID_SDK_ROOT")
            ?: android.sdkDirectory.absolutePath
        val ndkRootDir = File(sdkRoot, "ndk/25.2.9519653")
        val ndkBuildExe = File(ndkRootDir, ndkBinName).absolutePath
        val normalizedRoot = gstAndroidRoot.replace('\\', '/')
        val outBase = layout.buildDirectory.dir("gst-ndk").get().asFile.absolutePath.replace('\\', '/')
        val hostTag = if (isWindows) "windows-x86_64" else if (System.getProperty("os.name").lowercase().contains("mac")) "darwin-x86_64" else "linux-x86_64"
        val stlLibMap = mapOf(
            "arm64-v8a" to File(ndkRootDir, "toolchains/llvm/prebuilt/$hostTag/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so"),
            "armeabi-v7a" to File(ndkRootDir, "toolchains/llvm/prebuilt/$hostTag/sysroot/usr/lib/arm-linux-androideabi/libc++_shared.so")
        )

        doFirst {
            file("$outBase/java").mkdirs()
            file("$outBase/libs").mkdirs()
            file("$outBase/assets").mkdirs()
        }

        commandLine(
            ndkBuildExe,
            "NDK_PROJECT_PATH=.",
            "NDK_OUT=$outBase/obj",
            "NDK_LIBS_OUT=$outBase/libs",
            "APP_BUILD_SCRIPT=src/main/jni/Android.mk",
            "NDK_APPLICATION_MK=src/main/jni/Application.mk",
            "GSTREAMER_JAVA_SRC_DIR=$outBase/java",
            "GSTREAMER_ASSETS_DIR=$outBase/assets",
            "GSTREAMER_ROOT_ANDROID=$normalizedRoot",
            "-j4"
        )

        doLast {
            // libgstreamer_android.so has DT_NEEDED libc++_shared.so, which ndk-build skips
            // copying when the local module (taff_gst_rtc.c) is pure C.
            for ((abi, stlFile) in stlLibMap) {
                check(stlFile.isFile) { "Missing NDK libc++_shared.so at $stlFile" }
                val destDir = file("$outBase/libs/$abi")
                destDir.mkdirs()
                stlFile.copyTo(File(destDir, "libc++_shared.so"), overwrite = true)
            }
            // gstreamer-1.0.mk creates gst-android-build/ in projectDir; clean it after install.
            file("gst-android-build").deleteRecursively()
        }
    }

    tasks.matching { it.name == "preBuild" }.configureEach {
        dependsOn(buildGstNative)
    }
}
