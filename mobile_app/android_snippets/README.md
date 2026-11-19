# Android project tweaks (after `flutter create`)

1. **AndroidManifest.xml** – see `AndroidManifest_additions.xml` (camera + internet
   permission, `usesCleartextTraffic`).

2. **android/app/build.gradle(.kts)** – inside `defaultConfig { ... }` make sure:
   ```
   minSdk = 23          // Firebase Auth + camera need >= 23 (Kotlin DSL)
   // minSdkVersion 23  // (Groovy build.gradle)
   ```
   If `flutter run` says a plugin needs a higher minSdk / NDK version, use the
   number it prints.

3. **android/gradle.properties** – your laptop has 8 GB RAM; limit Gradle so
   VS Code + Flask can still run:
   ```
   org.gradle.jvmargs=-Xmx2048m -XX:MaxMetaspaceSize=512m
   org.gradle.daemon=true
   org.gradle.parallel=false
   ```

4. You do **not** need the Gradle 8.7 you installed globally – Flutter projects
   use their own Gradle wrapper (`android/gradlew`) and download the right
   version automatically.
