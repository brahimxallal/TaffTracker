plugins {
    id("org.jetbrains.kotlin.jvm")
}

kotlin {
    jvmToolchain(17)
    sourceSets {
        main {
            kotlin.srcDir("../app/src/main/java")
            kotlin.include("**/*TcpStreamer.kt", "**/PacketCodec.kt", "**/TaffControlServer.kt",
                "**/CameraLifecycle.kt", "**/PendingCommand.kt")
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
