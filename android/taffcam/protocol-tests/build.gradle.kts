import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("org.jetbrains.kotlin.jvm")
}

// Compiles for Java 17 with whatever JDK (17 or newer) runs Gradle, like the app module.
java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
    sourceSets {
        main {
            kotlin.srcDir("../app/src/main/java")
            kotlin.include("**/*TcpStreamer.kt", "**/PacketCodec.kt", "**/TaffControlServer.kt",
                "**/CameraLifecycle.kt", "**/PendingCommand.kt", "**/RtcWssClient.kt", "**/rtc/*.kt")
        }
        test {
            kotlin.srcDir("../app/src/test/java")
        }
    }
}

dependencies {
    implementation("org.json:json:20240303")
    testImplementation("junit:junit:4.13.2")
}

tasks.test {
    systemProperty("taffcam.vectors", rootProject.file("test-vectors.properties").absolutePath)
}
