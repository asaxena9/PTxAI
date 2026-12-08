import { existsSync, readFileSync } from "node:fs";
import { cp, mkdir, rm } from "node:fs/promises";
import { resolve } from "node:path";
import vinext from "vinext";
import { defineConfig, type Plugin } from "vite";

const SITE_CREATOR_PLACEHOLDER_DATABASE_ID =
  "00000000-0000-4000-8000-000000000000";

// `.openai/hosting.json` belongs to the hosting service the demo was deployed
// on and is kept out of git. Without it the app builds and runs locally with
// no hosting bindings, which is all a local build needs.
const HOSTING_FILE = resolve(process.cwd(), ".openai", "hosting.json");

const hostingConfig: { d1?: string | null; r2?: string | null } = existsSync(
  HOSTING_FILE,
)
  ? JSON.parse(readFileSync(HOSTING_FILE, "utf8"))
  : {};

const { d1, r2 } = hostingConfig;

// After a build, copies the hosting file (and database migrations, if any)
// into `dist/.openai` for the hosting service. Does nothing when the hosting
// file is absent, as in a fresh clone.
function hostingMetadata(): Plugin {
  let root = process.cwd();

  return {
    name: "hosting-metadata",
    apply: "build",
    configResolved(config) {
      root = config.root;
    },
    async closeBundle() {
      const hostingFile = resolve(root, ".openai", "hosting.json");
      if (!existsSync(hostingFile)) {
        return;
      }
      const outputDirectory = resolve(root, "dist", ".openai");
      await rm(outputDirectory, { recursive: true, force: true });
      await mkdir(outputDirectory, { recursive: true });
      await cp(hostingFile, resolve(outputDirectory, "hosting.json"));
      const migrations = resolve(root, "drizzle");
      if (existsSync(migrations)) {
        await cp(migrations, resolve(outputDirectory, "drizzle"), {
          recursive: true,
        });
      }
    },
  };
}

// macOS Seatbelt blocks FSEvents, so Codex previews need polling for HMR.
const isCodexSeatbeltSandbox = process.env.CODEX_SANDBOX === "seatbelt";

const localBindingConfig = {
  main: "./worker/index.ts",
  compatibility_flags: ["nodejs_compat"],
  d1_databases: d1
    ? [
        {
          binding: d1,
          database_name: "site-creator-d1",
          database_id: SITE_CREATOR_PLACEHOLDER_DATABASE_ID,
        },
      ]
    : [],
  r2_buckets: r2
    ? [
        {
          binding: r2,
          bucket_name: "site-creator-r2",
        },
      ]
    : [],
};

export default defineConfig(async () => {
  // Keep Wrangler and Miniflare state project-local. These are non-secret tool
  // settings; application environment belongs in ignored `.env*` files.
  process.env.WRANGLER_WRITE_LOGS ??= "false";
  process.env.WRANGLER_LOG_PATH ??= ".wrangler/logs";
  process.env.MINIFLARE_REGISTRY_PATH ??= ".wrangler/registry";

  // Wrangler snapshots its log path while the Cloudflare plugin is imported.
  const { cloudflare } = await import("@cloudflare/vite-plugin");

  return {
    server: isCodexSeatbeltSandbox
      ? { watch: { useFsEvents: false, usePolling: true } }
      : undefined,
    plugins: [
      vinext(),
      hostingMetadata(),
      cloudflare({
        viteEnvironment: { name: "rsc", childEnvironments: ["ssr"] },
        config: localBindingConfig,
      }),
    ],
  };
});
