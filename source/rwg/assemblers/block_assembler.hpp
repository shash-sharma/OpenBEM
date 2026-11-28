/**
* @file
* Classes for assembling RWG-based BEM operator matrix sub-blocks.
*/

#ifndef BEM_BLOCK_ASSEMBLER_H
#define BEM_BLOCK_ASSEMBLER_H

#include <vector>
#include <unordered_map>
#include <utility>
#include <memory>
#include <mutex>
#include <stdexcept>

#include "types.hpp"
#include "geometry/mesh/triangle_mesh.hpp"
#include "matrix/base.hpp"
#include "rwg/integrators/obs/base.hpp"
#include "rwg/integrators/obs/strategic.hpp"
#include "rwg/operators/base.hpp"
#include "rwg/assemblers/base.hpp"
#include "rwg/assemblers/assembler_domain.hpp"


namespace bem::rwg
{

/**
* \ingroup assm
* @{
*/

/**
* @brief Hash for a pair of face indices, used to key `BlockAssembler`'s per-face-pair
* integration cache.
*/
struct FacePairHash
{
    std::size_t operator()(const std::pair<Index, Index>& p) const noexcept
    {
        std::size_t h1 = std::hash<Index>{}(p.first);
        std::size_t h2 = std::hash<Index>{}(p.second);

        if constexpr (sizeof(std::size_t) >= 8)
            h2 += 0x9e3779b97f4a7c15ULL;
        else
            h2 += 0x9e3779b9U;

        return h1 ^ (h2 + (h1 << 6) + (h1 >> 2));
    }
};


/**
* @brief Class for assembling matrix sub-blocks for RWG observation and source functions.
*/
class BlockAssembler: public OperatorAssemblerBase
{
public:

    /**
    * @brief Constructs a `BlockAssembler` for a given assembler domain.
    * @param[in] domain - Interaction domain over which the operator matrix is to be assembled.
    * @param[in] index_set - Block index definition (optional).
    * @param[in] use_integration_cache - Whether to cache and reuse triangle-pair integrals (optional).
    * @details
    * When `use_integration_cache` is `true`, cached values are reused whenever `op and `k` are
    * unchanged from the previous call. An operator that is otherwise reconfigured between calls
    * should clear the cache in between using `clear_cache()`. If no `index_set` is provided,
    * nothing is assembled until `set_indices()` is called with a valid block definition.
    */
    BlockAssembler(
        const AssemblerDomain& domain,
        const IndexSet& index_set = IndexSet(EigRowVec<Index>(), EigRowVec<Index>()),
        const bool use_integration_cache = false
        ):
        domain_(domain),
        index_set_(index_set),
        use_integration_cache_(use_integration_cache)
    {
        if (domain_.pattern() != AssemblerPattern::ALL)
            throw std::invalid_argument(
                "BlockAssembler(): `domain` must have the `ALL` assembler pattern."
                );

        set_indices(index_set_);
        return;
    };


    /**
    * @brief Rescopes this assembler to a new index set.
    * @param[in] index_set - New block index definition.
    */
    void set_indices(const IndexSet& index_set) override;


    /**
    * @brief Assembles the operator matrix block for a given operator object.
    * @param[out] mat - Matrix to store the assembled operator block, sized to the block
    * defined by `index_set_`, with columns corresponding to source degrees of freedom, and rows
    * corresponding to observation degrees of freedom.
    * @param[in] op - Operator object that computes the coefficients to be assembled into `mat`.
    * @param[in] k - Complex wavenumber.
    */
    void assemble(
        MatrixBase<Complex>& mat,
        const OperatorBase& op,
        const Complex k
        ) override;


    /**
    * @brief Assembles the operator matrix blocks for several operators with the same degrees of freedom.
    * @param[out] mats - Matrix pointers to store the assembled operator blocks, each sized to the
    * block defined by `index_set_`.
    * @param[in] ops - Operators that compute the coefficients to be assembled into `mats`.
    * @param[in] k - Complex wavenumber.
    * @param[in] obs_integrator - Integration object for the observation triangle for all operators.
    */
    void assemble(
        std::vector<std::shared_ptr<MatrixBase<Complex>>>& mats,
        const std::vector<std::shared_ptr<OperatorBase>>& ops,
        const Complex k,
        ObsIntegratorBase& obs_integrator
        ) override;


    /**
    * @brief Assembles a sub-block of the operator matrix block for a given operator object.
    * @param[out] mat - Matrix to store the assembled operator sub-block, sized to exactly
    * `local_rows.size() x local_cols.size()`.
    * @param[in] op - Operator object that computes the coefficients to be assembled into `mat`.
    * @param[in] k - Complex wavenumber.
    * @param[in] local_rows - Local row indices (positions within `index_set_.rows()`) to assemble.
    * @param[in] local_cols - Local column indices (positions within `index_set_.cols()`) to assemble.
    * @details
    * Out-of-bounds entries in `local_rows`, `local_cols` are ignored (the corresponding row/column
    * of `mat` is left zero). A selection whose size equals `index_set_.num_rows()` (or `num_cols()`)
    * is assumed, not verified, to be `[0, 1, ..., n-1]`.
    */
    void assemble(
        MatrixBase<Complex>& mat,
        const OperatorBase& op,
        const Complex k,
        ConstEigRef<EigRowVec<Index>> local_rows,
        ConstEigRef<EigRowVec<Index>> local_cols
        );


    /**
    * @brief Discards cached triangle-pair integrals and resets the cache.
    */
    void clear_cache()
    {
        std::lock_guard<std::mutex> lock (integration_cache_mutex_);

        integration_cache_.clear();
        integration_cache_op_ = nullptr;
        integration_cache_k_ = 0;

        return;
    };


protected:

    /**
    * @brief Computes face pairs from `obs_faces` and `src_faces`, evaluates `op` for each,
    * and places results in `mat` (`out_rows x out_cols`) via `active_row_map`, `active_col_map`.
    */
    void assemble_from_faces(
        MatrixBase<Complex>& mat,
        const OperatorBase& op,
        const Complex k,
        ConstEigRef<EigRowVec<Index>> obs_faces,
        ConstEigRef<EigRowVec<Index>> src_faces,
        const std::unordered_map<Index, Index>& active_row_map,
        const std::unordered_map<Index, Index>& active_col_map,
        const Index out_rows,
        const Index out_cols
        );


    /**
    * @brief Fills operator values in the matrix.
    * @param[out] mat - Matrix to store the assembled operator coefficients.
    * @param[in] op - Operator object that computes the coefficients to be assembled into `mat`.
    * @param[in] face_pair - Observation (first entry) and source (second entry) triangle index pair.
    * @param[in] values - Operator values for each pair of observation and source degrees of
    * freedom. An empty matrix means the operator declined this triangle pair, and nothing is filled.
    * @param[in] active_row_map - Map from global observation indices to local row indices in `mat`.
    * @param[in] active_col_map - Map from global source indices to local column indices in `mat`.
    */
    void fill_matrix(
        MatrixBase<Complex>& mat,
        const OperatorBase& op,
        ConstEigRef<EigColVecN<Index, 2>> face_pair,
        ConstEigRef<EigMat<Complex>> values,
        const std::unordered_map<Index, Index>& active_row_map,
        const std::unordered_map<Index, Index>& active_col_map
        );


    const AssemblerDomain& domain_;
    IndexSet index_set_;
    std::unordered_map<Index, Index> row_map_;
    std::unordered_map<Index, Index> col_map_;

    const bool use_integration_cache_ = true;
    std::unordered_map<std::pair<Index, Index>, EigMat<Complex>, FacePairHash> integration_cache_;
    const OperatorBase* integration_cache_op_ = nullptr;
    Complex integration_cache_k_ = 0;
    std::mutex integration_cache_mutex_;

};

/**
* @}
*/

}

#ifndef BEM_LINKED
#include "rwg/assemblers/block_assembler.cpp"
#endif

#endif
