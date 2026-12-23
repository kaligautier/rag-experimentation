// `promptfoo view` 0.128.0 has no --host option and listens on every interface.
// Preloaded by `just eval-view`: binds servers that give no host to 127.0.0.1.
const net = require("node:net");

const listen = net.Server.prototype.listen;
net.Server.prototype.listen = function (...args) {
  if (typeof args[0] === "number" && typeof args[1] !== "string") {
    args.splice(1, 0, "127.0.0.1");
  }
  return listen.apply(this, args);
};
