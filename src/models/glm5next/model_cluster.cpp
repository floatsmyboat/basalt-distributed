#include "models/glm5next/model.hpp"
#include "models/glm5next/expert_catalog.hpp"
#include "basalt/core/expert_cluster.hpp"
#include "basalt/log.hpp"

namespace basalt::models::glm5next {
bool GlmModel::ensure_cluster(std::string& err) {
    if(cluster_) return true;
    core::ExpertClusterConfig config;core::ExpertCatalog catalog;core::ModelFile file;
    if(!core::read_expert_cluster(req_.expert_cluster,config,err) || !read_expert_catalog(path_,catalog,err) ||
       !file.open(path_,err)) return false;
    if(file.range("meta").size()>(16u<<20)) {err="glm5next: cluster metadata exceeds 16 MiB";return false;}
    if(!file.load_meta(err)) return false;
    cluster_=core::open_expert_cluster(file,catalog,config,err);
    if(!cluster_) return false;
    basalt::log::info("basalt glm5next","expert cluster admitted %llu workers; coordinator holds no main expert weights",
                      (unsigned long long)config.workers.size());
    return true;
}
}
