allprojects {
    repositories {
        google()
        mavenCentral()
    }
}

val newBuildDir: Directory =
    rootProject.layout.buildDirectory
        .dir("../../build")
        .get()
rootProject.layout.buildDirectory.value(newBuildDir)

subprojects {
    val newSubprojectBuildDir: Directory = newBuildDir.dir(project.name)
    project.layout.buildDirectory.value(newSubprojectBuildDir)
}
subprojects {
    project.evaluationDependsOn(":app")
}

// Published Flutter plugins (tflite_flutter 0.11) still declare compileSdk 31,
// but their AndroidX dependencies require 33+. AGP 9 treats that as an error,
// so lift every Android library module in this build to the app's compileSdk.
// `:app` is already evaluated here (see evaluationDependsOn above) and already
// uses the Flutter compileSdk, so it is skipped.
subprojects {
    if (name == "app") return@subprojects
    val liftCompileSdk = {
        val android = extensions.findByName("android")
        if (android != null) {
            android.javaClass.methods.firstOrNull {
                it.name == "compileSdkVersion" &&
                    it.parameterTypes.size == 1 &&
                    it.parameterTypes[0] == Int::class.javaPrimitiveType
            }?.invoke(android, 36)
        }
    }
    if (state.executed) liftCompileSdk() else afterEvaluate { liftCompileSdk() }
}

// AGP 9's lint crashes on a JavaDoc parsing bug in a Flutter plugin
// (image_picker_android/ExifDataCopier.java). Lint does not produce the APK,
// so the release "vital" lint tasks are skipped.
subprojects {
    tasks.matching { it.name.startsWith("lintVital") }.configureEach { enabled = false }
}

tasks.register<Delete>("clean") {
    delete(rootProject.layout.buildDirectory)
}
