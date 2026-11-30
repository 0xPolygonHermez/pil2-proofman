// FFI bindings for the pil2-stark C++ library
// These functions use C linkage (extern "C") so they have consistent names across platforms

#[allow(dead_code)]
extern "C" {
    pub fn build_const_tree_c(
        const_file: *const ::std::os::raw::c_char,
        stark_info_file: *const ::std::os::raw::c_char,
        const_tree_file: *const ::std::os::raw::c_char,
        ver_key_file: *const ::std::os::raw::c_char,
        out_root: *mut u64,
    ) -> ::std::os::raw::c_int;

    pub fn fflonk_setup_c(
        r1cs_file: *const ::std::os::raw::c_char,
        ptau_file: *const ::std::os::raw::c_char,
        zkey_file: *const ::std::os::raw::c_char,
    ) -> ::std::os::raw::c_int;

    pub fn plonk_setup_c(
        r1cs_file: *const ::std::os::raw::c_char,
        ptau_file: *const ::std::os::raw::c_char,
        zkey_file: *const ::std::os::raw::c_char,
    ) -> ::std::os::raw::c_int;

    pub fn plonk_circuit_stats_c(
        r1cs_file: *const ::std::os::raw::c_char,
        n_constraints: *mut u64,
        n_additions: *mut u64,
    ) -> ::std::os::raw::c_int;

    // SetupCtx
    // ========================================================================================
    pub fn n_hints_by_name(
        p_expression_bin: *mut ::std::os::raw::c_void, 
        hintName: *mut ::std::os::raw::c_char
    ) -> u64;
    
    pub fn get_hint_ids_by_name(
        p_expression_bin: *mut ::std::os::raw::c_void,
        hintIds: *mut u64,
        hintName: *mut ::std::os::raw::c_char,
    );

    // Stark Info
    // ========================================================================================
    pub fn stark_info_new(
        filename: *mut ::std::os::raw::c_char,
        recursive_final: bool,
        recursive: bool,
        verify_constraints: bool,
        verify: bool,
        gpu: bool,
    ) -> *mut ::std::os::raw::c_void;
    
    pub fn set_hash_family(fam: u8);

    pub fn get_proof_size(pStarkInfo: *mut ::std::os::raw::c_void) -> u64;

    pub fn get_n_publics(pStarkInfo: *mut ::std::os::raw::c_void) -> u64;

    pub fn get_proof_pinned_size(pStarkInfo: *mut ::std::os::raw::c_void) -> u64;

    pub fn register_host_memory(ptr: *mut ::std::os::raw::c_void, size: u64) -> u32;

    pub fn unregister_host_memory(ptr: *mut ::std::os::raw::c_void);

    pub fn wait_trace_h2d_done(d_buffers: *mut ::std::os::raw::c_void, stream_id: u64, instance_id: u64);
    pub fn bus_sketch_init(
        d_buffers: *mut ::std::os::raw::c_void,
        opids: *mut u64,
        widths: *mut u64,
        n_slots: u64,
        capacity: u64,
        levels: u64,
        sampled_capacity: u64,
        trace_hashes: *mut u64,
        n_trace: u64,
        rec_cap: u64,
    ) -> u64;
    pub fn bus_sketch_instance(
        p_setup_ctx: *mut ::std::os::raw::c_void,
        airgroup_id: u64,
        air_id: u64,
        instance_id: u64,
        d_buffers: *mut ::std::os::raw::c_void,
        stream_id: u64,
        err: *mut ::std::os::raw::c_char,
        err_len: u64,
    ) -> u64;
    pub fn bus_sketch_collect(d_buffers: *mut ::std::os::raw::c_void, out: *mut u64, out_len: u64, too_wide: *mut u64)
        -> u64;
    pub fn bus_sketch_free(d_buffers: *mut ::std::os::raw::c_void);
    pub fn bus_trace_collect(
        d_buffers: *mut ::std::os::raw::c_void,
        recs: *mut u64,
        rec_words: u64,
        vals: *mut u64,
        val_words: u64,
        tuple: u64,
        kept: *mut u64,
    ) -> u64;

    pub fn set_memory_expressions(pStarkInfo: *mut ::std::os::raw::c_void, nTmp1: u64, nTmp3: u64);
    
    pub fn get_map_total_n(pStarkInfo: *mut ::std::os::raw::c_void) -> u64;
        
    
    pub fn get_map_total_n_custom_commits_fixed(pStarkInfo: *mut ::std::os::raw::c_void) -> u64;
    
    pub fn get_tree_size(pStarkInfo: *mut ::std::os::raw::c_void) -> u64;
    
    pub fn stark_info_free(pStarkInfo: *mut ::std::os::raw::c_void);

    // Const Pols
    // ========================================================================================
    pub fn load_const_tree(
        pStarkInfo: *mut ::std::os::raw::c_void,
        pConstTree: *mut ::std::os::raw::c_void,
        treeFilename: *mut ::std::os::raw::c_char,
        constTreeSize: u64,
        verkeyFilename: *mut ::std::os::raw::c_char,
    ) -> bool;
    
    pub fn load_const_pols(
        pConstPols: *mut ::std::os::raw::c_void,
        constFilename: *mut ::std::os::raw::c_char,
        constSize: u64,
    );
    
    pub fn get_const_tree_size(pStarkInfo: *mut ::std::os::raw::c_void) -> u64;

    pub fn get_const_size(pStarkInfo: *mut ::std::os::raw::c_void) -> u64;

    pub fn calculate_words_per_row(
        pStarkinfo: *mut ::std::os::raw::c_void,
        constPolsPath: *mut ::std::os::raw::c_char,
    ) -> u64;

    pub fn init_gpu_setup(arity: u64);

    pub fn pack_const_pols(
        pStarkinfo: *mut ::std::os::raw::c_void,
        pConstPols: *mut ::std::os::raw::c_void,
        constFile: *mut ::std::os::raw::c_char,
    );

    pub fn tile_const_pols(
        pStarkInfo: *mut ::std::os::raw::c_void,
        pConstPols: *mut ::std::os::raw::c_void,
        constFile: *mut ::std::os::raw::c_char,
        pConstTree: *mut ::std::os::raw::c_void,
        constTreeFile: *mut ::std::os::raw::c_char,
        unified_buffer_gpu: *mut ::std::os::raw::c_void,
    ); 

    pub fn prepare_blocks(pol: *mut u64, N: u64, nCols: u64, unified_buffer_gpu: *mut ::std::os::raw::c_void);

    pub fn calculate_const_tree(
        pStarkInfo: *mut ::std::os::raw::c_void,
        pConstPolsAddress: *mut ::std::os::raw::c_void,
        pConstTree: *mut ::std::os::raw::c_void,
        unified_buffer_gpu: *mut ::std::os::raw::c_void,
    );

    pub fn calculate_const_tree_bn128(
        pStarkInfo: *mut ::std::os::raw::c_void,
        pConstPolsAddress: *mut ::std::os::raw::c_void,
        pConstTree: *mut ::std::os::raw::c_void,
    );
    
    pub fn write_const_tree(
        pStarkInfo: *mut ::std::os::raw::c_void,
        pConstTreeAddress: *mut ::std::os::raw::c_void,
        treeFilename: *mut ::std::os::raw::c_char,
    );

    pub fn write_const_tree_bn128(
        pStarkInfo: *mut ::std::os::raw::c_void,
        pConstTreeAddress: *mut ::std::os::raw::c_void,
        treeFilename: *mut ::std::os::raw::c_char,
    );

    pub fn verify_root_bn128_from_tree(
        treeFilename: *mut ::std::os::raw::c_char,
        expectedRoot: *mut ::std::os::raw::c_char,
    ) -> bool;

    // Expressions Bin
    // ========================================================================================
    pub fn expressions_bin_new(
        filename: *mut ::std::os::raw::c_char,
        global: bool,
        verifier: bool,
    ) -> *mut ::std::os::raw::c_void;
    
    pub fn get_max_n_tmp1(pExpressionsBin: *mut ::std::os::raw::c_void) -> u64;
    
    pub fn get_max_n_tmp3(pExpressionsBin: *mut ::std::os::raw::c_void) -> u64;
    
    pub fn get_max_args(pExpressionsBin: *mut ::std::os::raw::c_void) -> u64;
    
    pub fn get_max_ops(pExpressionsBin: *mut ::std::os::raw::c_void) -> u64;

    pub fn get_operations_quotient(pExpressionsBin: *mut ::std::os::raw::c_void, pStarkInfo: *mut ::std::os::raw::c_void) -> u64;

    pub fn expressions_bin_free(pExpressionsBin: *mut ::std::os::raw::c_void);

    // Hints
    // ========================================================================================
    pub fn get_hint_field(
        pSetupCtx: *mut ::std::os::raw::c_void,
        airgroupId: u64,
        airId: u64,
        stepsParams: *mut ::std::os::raw::c_void,
        hintFieldValues: *mut ::std::os::raw::c_void,
        hintId: u64,
        hintFieldName: *mut ::std::os::raw::c_char,
        hintOptions: *mut ::std::os::raw::c_void,
        d_buffers: *mut ::std::os::raw::c_void,
        streamId: u64,
        constant: bool,
    );
    
    pub fn get_hint_field_values(
        pSetupCtx: *mut ::std::os::raw::c_void,
        hintId: u64,
        hintFieldName: *mut ::std::os::raw::c_char,
    ) -> u64;
    
    pub fn get_hint_field_sizes(
        pSetupCtx: *mut ::std::os::raw::c_void,
        hintFieldValues: *mut ::std::os::raw::c_void,
        hintId: u64,
        hintFieldName: *mut ::std::os::raw::c_char,
        hintOptions: *mut ::std::os::raw::c_void,
    );
    
    pub fn mul_hint_fields(
        pSetupCtx: *mut ::std::os::raw::c_void,
        stepsParams: *mut ::std::os::raw::c_void,
        nHints: u64,
        hintId: *mut u64,
        hintFieldNameDest: *mut *mut ::std::os::raw::c_char,
        hintFieldName1: *mut *mut ::std::os::raw::c_char,
        hintFieldName2: *mut *mut ::std::os::raw::c_char,
        hintOptions1: *mut *mut ::std::os::raw::c_void,
        hintOptions2: *mut *mut ::std::os::raw::c_void,
    );
    
    pub fn acc_hint_field(
        pSetupCtx: *mut ::std::os::raw::c_void,
        stepsParams: *mut ::std::os::raw::c_void,
        hintId: u64,
        hintFieldNameDest: *mut ::std::os::raw::c_char,
        hintFieldNameAirgroupVal: *mut ::std::os::raw::c_char,
        hintFieldName: *mut ::std::os::raw::c_char,
        add: bool,
    );
    
    pub fn acc_mul_hint_fields(
        pSetupCtx: *mut ::std::os::raw::c_void,
        stepsParams: *mut ::std::os::raw::c_void,
        hintId: u64,
        hintFieldNameDest: *mut ::std::os::raw::c_char,
        hintFieldNameAirgroupVal: *mut ::std::os::raw::c_char,
        hintFieldName1: *mut ::std::os::raw::c_char,
        hintFieldName2: *mut ::std::os::raw::c_char,
        hintOptions1: *mut ::std::os::raw::c_void,
        hintOptions2: *mut ::std::os::raw::c_void,
        add: bool,
    );
    
    pub fn update_airgroupvalue(
        pSetupCtx: *mut ::std::os::raw::c_void,
        stepsParams: *mut ::std::os::raw::c_void,
        hintId: u64,
        hintFieldNameAirgroupVal: *mut ::std::os::raw::c_char,
        hintFieldName1: *mut ::std::os::raw::c_char,
        hintFieldName2: *mut ::std::os::raw::c_char,
        hintOptions1: *mut ::std::os::raw::c_void,
        hintOptions2: *mut ::std::os::raw::c_void,
        add: bool,
    ) -> u64;
    
    pub fn set_hint_field(
        pSetupCtx: *mut ::std::os::raw::c_void,
        stepsParams: *mut ::std::os::raw::c_void,
        values: *mut ::std::os::raw::c_void,
        hintId: u64,
        hintFieldName: *mut ::std::os::raw::c_char,
    ) -> u64;
    
    pub fn get_hint_id(
        pSetupCtx: *mut ::std::os::raw::c_void,
        hintId: u64,
        hintFieldName: *mut ::std::os::raw::c_char,
    ) -> u64;

    // Calculate impols expressions
    // ========================================================================================
    pub fn calculate_impols_expressions(
        pSetupCtx: *mut ::std::os::raw::c_void,
        step: u64,
        stepsParams: *mut ::std::os::raw::c_void,
    );

    pub fn calculate_witness_expr(
        pSetupCtx: *mut ::std::os::raw::c_void,
        stepsParams: *mut ::std::os::raw::c_void,
    );

    // Custom Commits
    // ========================================================================================
    pub fn custom_commit_size(pSetup: *mut ::std::os::raw::c_void, commitId: u64) -> u64;
    
    pub fn load_custom_commit(
        pSetup: *mut ::std::os::raw::c_void,
        commitId: u64,
        buffer: *mut ::std::os::raw::c_void,
        customCommitFile: *mut ::std::os::raw::c_char,
        wordsPerRow: u64,
    );

    pub fn write_custom_commit(
        root: *mut ::std::os::raw::c_void,
        arity: u64,
        nBits: u64,
        nBitsExt: u64,
        nCols: u64,
        d_buffers: *mut ::std::os::raw::c_void,
        buffer: *mut ::std::os::raw::c_void,
        bufferFile: *mut ::std::os::raw::c_char,
    );

    // Witness Commit
    // ========================================================================================
    pub fn commit_witness(
        pSetupCtx: *mut ::std::os::raw::c_void,
        params: *mut ::std::os::raw::c_void,
        instanceId: u64,
        airgroupId: u64,
        airId: u64,
        root: *mut ::std::os::raw::c_void,
        d_buffers: *mut ::std::os::raw::c_void,
        customCommitsFixedPath: *mut ::std::os::raw::c_char,
    ) -> u64;

    // Constraints Verification
    // ========================================================================================
    pub fn get_n_constraints(pSetupCtx: *mut ::std::os::raw::c_void) -> u64;
    
    pub fn get_constraints_lines_sizes(pSetupCtx: *mut ::std::os::raw::c_void, constraintsLinesSizes: *mut u64);
    
    pub fn get_constraints_lines(pSetupCtx: *mut ::std::os::raw::c_void, constraintsLines: *mut *mut u8);

    pub fn initialize_instance(
        pSetupCtx: *mut ::std::os::raw::c_void,
        airgroupId: u64,
        airId: u64,
        instanceId: u64,
        stepsParams: *mut ::std::os::raw::c_void,
        d_buffers: *mut ::std::os::raw::c_void,
        customCommitsFixedPath: *mut ::std::os::raw::c_char,
    ) -> u64;

    pub fn calculate_trace_instance(
        pSetupCtx: *mut ::std::os::raw::c_void,
        airgroupId: u64,
        airId: u64,
        stepsParams: *mut ::std::os::raw::c_void,
        d_buffers: *mut ::std::os::raw::c_void,
        streamId: u64,
    );

    pub fn verify_constraints(
        pSetupCtx: *mut ::std::os::raw::c_void,
        airgroupId: u64,
        airId: u64,
        stepsParams: *mut ::std::os::raw::c_void,
        constraintsInfo: *mut ::std::os::raw::c_void,
        d_buffers: *mut ::std::os::raw::c_void,
        streamId: u64,
    );

    // Global Constraints
    // ========================================================================================
    pub fn get_n_global_constraints(p_globalinfo_bin: *mut ::std::os::raw::c_void) -> u64;
    
    pub fn get_global_constraints_lines_sizes(
        p_globalinfo_bin: *mut ::std::os::raw::c_void,
        constraintsLinesSizes: *mut u64,
    );
    
    pub fn get_global_constraints_lines(p_globalinfo_bin: *mut ::std::os::raw::c_void, constraintsLines: *mut *mut u8);
    
    pub fn verify_global_constraints(
        globalInfoFile: *mut ::std::os::raw::c_char,
        globalBin: *mut ::std::os::raw::c_void,
        publics: *mut ::std::os::raw::c_void,
        challenges: *mut ::std::os::raw::c_void,
        proofValues: *mut ::std::os::raw::c_void,
        airgroupValues: *mut *mut ::std::os::raw::c_void,
        globalConstraintsInfo: *mut ::std::os::raw::c_void,
    );
    
    pub fn get_hint_field_global_constraints_values(
        p_globalinfo_bin: *mut ::std::os::raw::c_void,
        hintId: u64,
        hintFieldName: *mut ::std::os::raw::c_char,
    ) -> u64;
    
    pub fn get_hint_field_global_constraints_sizes(
        globalInfoFile: *mut ::std::os::raw::c_char,
        p_globalinfo_bin: *mut ::std::os::raw::c_void,
        hintFieldValues: *mut ::std::os::raw::c_void,
        hintId: u64,
        hintFieldName: *mut ::std::os::raw::c_char,
        print_expression: bool,
    );
    
    pub fn get_hint_field_global_constraints(
        globalInfoFile: *mut ::std::os::raw::c_char,
        p_globalinfo_bin: *mut ::std::os::raw::c_void,
        hintFieldValues: *mut ::std::os::raw::c_void,
        publics: *mut ::std::os::raw::c_void,
        challenges: *mut ::std::os::raw::c_void,
        proofValues: *mut ::std::os::raw::c_void,
        airgroupValues: *mut *mut ::std::os::raw::c_void,
        hintId: u64,
        hintFieldName: *mut ::std::os::raw::c_char,
        print_expression: bool,
    );
    
    pub fn set_hint_field_global_constraints(
        globalInfoFile: *mut ::std::os::raw::c_char,
        p_globalinfo_bin: *mut ::std::os::raw::c_void,
        proofValues: *mut ::std::os::raw::c_void,
        values: *mut ::std::os::raw::c_void,
        hintId: u64,
        hintFieldName: *mut ::std::os::raw::c_char,
    ) -> u64;

    // Proof Generation
    // ========================================================================================
    pub fn gen_proof(
        pSetupCtx: *mut ::std::os::raw::c_void,
        airgroupId: u64,
        airId: u64,
        instanceId: u64,
        params: *mut ::std::os::raw::c_void,
        globalChallenge: *mut ::std::os::raw::c_void,
        proofBuffer: *mut u64,
        proofFile: *mut ::std::os::raw::c_char,
        d_buffers: *mut ::std::os::raw::c_void,
        streamId: u64,
        constPolsPath: *mut ::std::os::raw::c_char,
        constTreePath: *mut ::std::os::raw::c_char,
        customCommitsFixedPath: *mut ::std::os::raw::c_char,
        selfContained: bool,
        contributionRoot: *mut ::std::os::raw::c_void,
    ) -> u64;
    
    pub fn gen_recursive_proof(
        pSetupCtx: *mut ::std::os::raw::c_void,
        airgroupId: u64,
        airId: u64,
        instanceId: u64,
        witness: *mut ::std::os::raw::c_void,
        aux_trace: *mut ::std::os::raw::c_void,
        pConstPols: *mut ::std::os::raw::c_void,
        pConstTree: *mut ::std::os::raw::c_void,
        pPublicInputs: *mut ::std::os::raw::c_void,
        proofBuffer: *mut u64,
        proof_file: *mut ::std::os::raw::c_char,
        vadcop: bool,
        d_buffers: *mut ::std::os::raw::c_void,
        constPolsPath: *mut ::std::os::raw::c_char,
        constTreePath: *mut ::std::os::raw::c_char,
        proofType: *mut ::std::os::raw::c_char,
        force_recursive_stream: bool,
        recurser_id: *mut ::std::os::raw::c_char,
        streamId_: u64,
    ) -> u64;

    pub fn reserve_best_stream_nonblock(
        d_buffers_: *mut ::std::os::raw::c_void,
        airgroupId: u64,
        airId: u64,
        proofType: *mut ::std::os::raw::c_char,
        recursive: bool,
        force_recursive: bool,
    ) -> u32;

    pub fn reserve_stream_if_free(
        d_buffers_: *mut ::std::os::raw::c_void,
        streamId: u32,
        airgroupId: u64,
        airId: u64,
        proofType: *mut ::std::os::raw::c_char,
        force_recursive: bool,
    ) -> u32;

    pub fn release_stream_reservation(d_buffers_: *mut ::std::os::raw::c_void, streamId: u32);

    pub fn calculate_const_tree_fixed(
        pSetupCtx_: *mut ::std::os::raw::c_void,
        airgroupId: u64,
        airId: u64,
        proofType: *mut ::std::os::raw::c_char,
        d_buffers_: *mut ::std::os::raw::c_void
    );
    
    pub fn expand_gate_bands(
        witness: *mut ::std::os::raw::c_void,
        execData: *mut u64,
        nCols: u64,
        execWords: u64,
        N: u64,
    ) -> u64;
    
    pub fn gen_recursive_proof_final(
        pSetupCtx: *mut ::std::os::raw::c_void,
        airgroupId: u64,
        airId: u64,
        instanceId: u64,
        witness: *mut ::std::os::raw::c_void,
        aux_trace: *mut ::std::os::raw::c_void,
        pConstPols: *mut ::std::os::raw::c_void,
        pConstTree: *mut ::std::os::raw::c_void,
        pPublicInputs: *mut ::std::os::raw::c_void,
        proof_file: *mut ::std::os::raw::c_char,
        prover_buffer_size: u64,
        d_buffers: *mut ::std::os::raw::c_void,
    ) -> *mut ::std::os::raw::c_void;

    // Stream Management
    // ========================================================================================
    pub fn get_stream_proofs(d_buffers_: *mut ::std::os::raw::c_void);
    
    pub fn get_stream_proofs_non_blocking(d_buffers_: *mut ::std::os::raw::c_void);
    
    pub fn get_stream_id_proof(d_buffers_: *mut ::std::os::raw::c_void, streamId: u64);

    // Aggregation
    // ========================================================================================
    pub fn add_publics_aggregation(
        pProof: *mut ::std::os::raw::c_void,
        offset: u64,
        pPublics: *mut ::std::os::raw::c_void,
        nPublicsAggregation: u64,
    );
    
    // Final proof
    // ========================================================================================

    pub fn init_final_snark_prover(zkeyFile: *mut ::std::os::raw::c_char, d_buffers_recursivef: *mut ::std::os::raw::c_void) -> *mut ::std::os::raw::c_void;

    pub fn get_snark_protocol_id(prover: *mut ::std::os::raw::c_void) -> u64;

    pub fn free_final_snark_prover(prover: *mut ::std::os::raw::c_void);

    pub fn gen_final_snark_proof(
        proverSnark: *mut ::std::os::raw::c_void,
        circomWitnessFinal: *mut ::std::os::raw::c_void,
        proof: *mut u8,
        publicsSnark: *mut u8,
        d_buffers_recursivef: *mut ::std::os::raw::c_void,
    );

    pub fn pre_allocate_final_snark_prover(prover: *mut ::std::os::raw::c_void, unified_buffer_gpu: *mut ::std::os::raw::c_void, d_buffers_recursivef: *mut ::std::os::raw::c_void);

    pub fn reserve_recursivef_aux_trace(
        d_buffers_recursivef: *mut ::std::os::raw::c_void,
        bytes: u64,
        out_bytes: *mut u64,
    ) -> *mut ::std::os::raw::c_void;

    pub fn free_json_string(json_str: *mut ::std::os::raw::c_char);

    pub fn free_recursivef_proof(zkin: *mut ::std::os::raw::c_void);

    pub fn snark_proof_bytes_to_json(
        proof_bytes: *const u8,
        proof_size: u64,
        public_bytes: *const u8,
        public_size: u64,
        protocol_id: ::std::os::raw::c_int,
        proof_json_out: *mut *mut ::std::os::raw::c_char,
        publics_json_out: *mut *mut ::std::os::raw::c_char,
    );

    // Utilities
    // ========================================================================================
    pub fn setLogLevel(level: u64);

    // Verification
    // ========================================================================================
    pub fn stark_verify(
        jProof: *mut u64,
        pStarkInfo: *mut ::std::os::raw::c_void,
        pExpressionsBin: *mut ::std::os::raw::c_void,
        verkey: *mut ::std::os::raw::c_char,
        pPublics: *mut ::std::os::raw::c_void,
        pProofValues: *mut ::std::os::raw::c_void,
        challenges: *mut ::std::os::raw::c_void,
    ) -> bool;
    
    pub fn stark_verify_bn128(
        jProof: *mut ::std::os::raw::c_void,
        pStarkInfo: *mut ::std::os::raw::c_void,
        pExpressionsBin: *mut ::std::os::raw::c_void,
        verkey: *mut ::std::os::raw::c_char,
        pPublics: *mut ::std::os::raw::c_void,
    ) -> bool;
    
    pub fn stark_verify_from_file(
        proof: *mut ::std::os::raw::c_char,
        pStarkInfo: *mut ::std::os::raw::c_void,
        pExpressionsBin: *mut ::std::os::raw::c_void,
        verkey: *mut ::std::os::raw::c_char,
        pPublics: *mut ::std::os::raw::c_void,
        pProofValues: *mut ::std::os::raw::c_void,
        challenges: *mut ::std::os::raw::c_void,
    ) -> bool;

    // Fixed Columns
    // ========================================================================================
    pub fn write_fixed_cols_bin(
        binFile: *mut ::std::os::raw::c_char,
        airgroupName: *mut ::std::os::raw::c_char,
        airName: *mut ::std::os::raw::c_char,
        N: u64,
        nFixedPols: u64,
        fixedPolsInfo: *mut ::std::os::raw::c_void,
    );

    // OpenMP
    // ========================================================================================
    pub fn get_omp_max_threads() -> u64;
    
    pub fn set_omp_num_threads(num_threads: u64);

    // GPU/Device Management
    // ========================================================================================
    pub fn gen_device_buffers(
        node_rank: u32,
        node_size: u32,
        numa_nodes: *const i32,
        arity: u32,
        max_n_bits_ext: u32,
    ) -> *mut ::std::os::raw::c_void;

    pub fn gen_device_buffers_recursivef(
        pSetupCtx_: *mut ::std::os::raw::c_void,
        proverBufferSize: u64,
        d_commit_buffers: *mut ::std::os::raw::c_void,
        verkey: *mut ::std::os::raw::c_char,
    ) -> *mut ::std::os::raw::c_void;

    pub fn use_packed_trace(
        d_commit_buffers: *mut ::std::os::raw::c_void,
        packed_trace: bool,
    );

    pub fn register_instruction_table(
        d_commit_buffers: *mut ::std::os::raw::c_void,
        airgroup_id: u64,
        air_id: u64,
        table: *const u64,
        num_entries: u64,
        words_per_entry: u64,
    );

    pub fn free_device_buffers_recursivef(d_buffers: *mut ::std::os::raw::c_void);
    
    pub fn free_device_buffers(d_buffers: *mut ::std::os::raw::c_void);
    
    pub fn upload_custom_commit_packed(
        airgroupId: u64,
        airId: u64,
        proofType: *mut ::std::os::raw::c_char,
        customFile: *mut ::std::os::raw::c_char,
        wordsPerRow: u64,
        pSetupCtx_: *mut ::std::os::raw::c_void,
        d_buffers_: *mut ::std::os::raw::c_void,
        onlyFirstGPU: bool,
    );

    pub fn reserve_custom_commit_slot(
        airgroupId: u64,
        airId: u64,
        proofType: *mut ::std::os::raw::c_char,
        offset: u64,
        reservedWords: u64,
        d_buffers_: *mut ::std::os::raw::c_void,
        onlyFirstGPU: bool,
    );

    pub fn load_device_const_pols(
        airgroupId: u64,
        airId: u64,
        initial_offset: u64,
        d_buffers: *mut ::std::os::raw::c_void,
        constFilename: *mut ::std::os::raw::c_char,
        constSize: u64,
        proofType: *mut ::std::os::raw::c_char,
        onlyFirstGPU: bool,
        alreadyLoaded: bool,
    );
    
    pub fn load_device_setup(
        airgroupId: u64,
        airId: u64,
        proofType: *mut ::std::os::raw::c_char,
        pSetupCtx_: *mut ::std::os::raw::c_void,
        d_buffers_: *mut ::std::os::raw::c_void,
        verkeyRoot_: *mut ::std::os::raw::c_void,
        packedInfo_: *mut ::std::os::raw::c_void,
        execData: *mut u64,
        execWords: u64,
    );
    
    pub fn gen_device_streams(
        d_buffers_: *mut ::std::os::raw::c_void,
        nStreams: u64,
        nStreamsRecursive: u64,
        auxTraceSizes: *const u64,
        maxSizeProverBufferAggregation: u64,
        maxProofSize: u64,
        merkle_tree_arity: u64,
    ) -> u64;

    pub fn alloc_device_large_buffers(
        d_buffers_: *mut ::std::os::raw::c_void,
        auxTraceRecursiveArea: u64,
        totalConstPols: u64,
        totalConstPolsAggregation: u64,
        unifiedBufferPadArea: u64,
        prefetchRegionArea: u64,
        phaseAAliasOffset: u64,
        lateRegionBytes: u64,
        nSlots: u64,
        slotBytes: u64,
        headroomBytes: u64,
    );

    pub fn configure_prefetch_zone(d_buffers_: *mut ::std::os::raw::c_void, witnessBytes: u64, nUnits: u32);
    pub fn stage_witness(
        d_buffers_: *mut ::std::os::raw::c_void,
        instanceId: u64,
        trace: *mut ::std::os::raw::c_void,
        total_size: u64,
        host_sync: bool,
    ) -> i64;
    pub fn release_staged_witness(d_buffers_: *mut ::std::os::raw::c_void, instanceId: u64);
    pub fn get_mops_floor_bytes() -> u64;
    pub fn get_post_alloc_headroom_bytes() -> u64;
    pub fn configure_const_slot_cache(
        d_buffers_: *mut ::std::os::raw::c_void,
        bigElems: u64,
        normalElems: u64,
        nLru: u32,
    ) -> u64;
    pub fn pin_const_slot(d_buffers_: *mut ::std::os::raw::c_void, key: i64, elems: u64) -> u64;
    pub fn set_basic_fixed_on_host(d_buffers_: *mut ::std::os::raw::c_void, onHost: bool);
    pub fn load_host_const_pols(airgroupId: u64, airId: u64, proofType: *mut ::std::os::raw::c_char, key: i64, constFilename: *mut ::std::os::raw::c_char, constSize: u64, d_buffers_: *mut ::std::os::raw::c_void);
    pub fn set_pipeline_mode(d_buffers_: *mut ::std::os::raw::c_void, enable: bool);
    pub fn configure_phase_b(d_buffers_: *mut ::std::os::raw::c_void);
    pub fn set_phase_b(d_buffers_: *mut ::std::os::raw::c_void, state: u32) -> i64;
    pub fn harvest_pipeline(d_buffers_: *mut ::std::os::raw::c_void);
    pub fn dump_pipeline_state(d_buffers_: *mut ::std::os::raw::c_void);
    
    pub fn reset_device_streams(
        d_buffers_: *mut ::std::os::raw::c_void,
    );
    
    pub fn check_device_memory(
        node_rank: u32,
        node_size: u32,
    ) -> u64;
    
    pub fn get_num_gpus() -> u64;
    pub fn set_gpu_mode(use_gpu: bool) -> bool;

    pub fn get_unified_buffer_gpu(d_buffers: *mut ::std::os::raw::c_void) -> *mut ::std::os::raw::c_void;
    pub fn get_unified_buffer_gpu_size(d_buffers: *mut ::std::os::raw::c_void) -> u64;
    pub fn acquire_first_gpu_buffer(d_buffers: *mut ::std::os::raw::c_void);
    pub fn release_first_gpu_buffer(d_buffers: *mut ::std::os::raw::c_void);
    pub fn is_first_gpu_buffer_borrowed(d_buffers: *mut ::std::os::raw::c_void) -> u32;
    pub fn get_first_gpu_id(d_buffers: *mut ::std::os::raw::c_void) -> u32;
    pub fn get_first_gpu_buffer(d_buffers: *mut ::std::os::raw::c_void) -> *mut ::std::os::raw::c_void;

    pub fn get_layout_offset(d_buffers: *mut ::std::os::raw::c_void, which: u32) -> u64;
    pub fn restore_after_carve(d_buffers: *mut ::std::os::raw::c_void);
    pub fn debug_clobber_unified(d_buffers: *mut ::std::os::raw::c_void);
    pub fn invalidate_stream_contexts(d_buffers: *mut ::std::os::raw::c_void);
    pub fn get_stream_commit_slots(d_buffers: *mut ::std::os::raw::c_void) -> u64;
    pub fn get_stream_commit_gpus(d_buffers: *mut ::std::os::raw::c_void) -> u64;
    pub fn stream_commit_slot_bytes(
        pSetupCtx: *mut ::std::os::raw::c_void,
        airgroupId: u64,
        airId: u64,
        nBits: u64,
        nBitsExt: u64,
        nCols: u64,
        wordsPerRow: u64,
        inputBytes: u64,
        packed: u64,
        indexed: u64,
    ) -> u64;
    pub fn configure_stream_commit_slots(d_buffers: *mut ::std::os::raw::c_void);
    pub fn commit_witness_streaming(
        d_buffers: *mut ::std::os::raw::c_void,
        slot_idx: u64,
        instance_id: u64,
        airgroup_id: u64,
        air_id: u64,
        packed: *mut ::std::os::raw::c_void,
        n_bits: u64,
        n_bits_ext: u64,
        n_cols: u64,
        words_per_row: u64,
        col_widths: *mut ::std::os::raw::c_void,
        root: *mut ::std::os::raw::c_void,
        params: *mut ::std::os::raw::c_void,
    ) -> i64;
    pub fn stream_commit_pause();
    pub fn get_unified_buffer_gpu_for_recursivef(d_buffers: *mut ::std::os::raw::c_void, d_buffers_recursivef: *mut ::std::os::raw::c_void) -> *mut ::std::os::raw::c_void;

    pub fn load_fixed_pols_recursivef(pSetupCtx: *mut ::std::os::raw::c_void, pConstTree: *mut ::std::os::raw::c_void, d_buffers: *mut ::std::os::raw::c_void);

    // Callback Management
    // ========================================================================================
    pub fn register_proof_done_callback(cb: ProofDoneCallback);
    
    pub fn launch_callback(instanceId: u64, proofType: *mut ::std::os::raw::c_char);

    // MPI calls
    // ========================================================================================
    pub fn initialize_agg_readiness_tracker();
    pub fn free_agg_readiness_tracker();
    pub fn agg_is_ready() -> i32;
    pub fn reset_agg_readiness_tracker();
}

extern "C" {
    pub fn register_mul_vt(
        airgroupId: u64,
        airId: u64,
        numRows: u64,
        numCols: u64,
        tableIds: *const u64,
        accBases: *const u64,
        nTables: u64,
    );
    // GPU witness kernels. Defined in gpu_witness_api.cpp, which compiles into BOTH
    // libraries, so these link on a CPU-only build too (where nothing registers).
    pub fn gpu_witness_register(
        d_buffers: *mut ::std::os::raw::c_void,
        airgroup_id: u64,
        air_id: u64,
        bytes_per_op: u64,
        input_bytes_max: u64,
        emits: ::std::os::raw::c_int,
        fill: crate::GpuWitnessFillFn,
    );
    pub fn gpu_witness_clear(d_buffers: *mut ::std::os::raw::c_void);
    pub fn gpu_witness_count(d_buffers: *mut ::std::os::raw::c_void) -> u64;
    pub fn gpu_witness_is_registered(d_buffers: *mut ::std::os::raw::c_void, airgroup_id: u64, air_id: u64) -> ::std::os::raw::c_int;

    pub fn mul_register_range_tables(table_ids: *const u64, biases: *const i64, n: u64);
    pub fn mul_register_table_map(table_id: u64, kv: *const u64, n: u64, slots: u64, n_key: u64);

    pub fn mul_migrated_tables(out: *mut u64, cap: u64) -> u64;
    pub fn mul_alloc(d_buffers: *mut ::std::os::raw::c_void);
    pub fn mul_scatter(
        pSetupCtx: *mut ::std::os::raw::c_void,
        params: *mut ::std::os::raw::c_void,
        airgroupId: u64,
        airId: u64,
        auxReady: u64,
    );
    pub fn mul_air_has_jobs(pSetupCtx: *mut ::std::os::raw::c_void, airgroupId: u64, airId: u64) -> u64;
    pub fn late_region_bytes(withPeers: u64) -> u64;
    pub fn mul_air_reads_aux(pSetupCtx: *mut ::std::os::raw::c_void, airgroupId: u64, airId: u64) -> u64;
    pub fn mul_air_plan_error(
        pSetupCtx: *mut ::std::os::raw::c_void,
        airgroupId: u64,
        airId: u64,
        out: *mut ::std::os::raw::c_char,
        cap: u64,
    ) -> u64;
    pub fn mul_proves_hints(pSetupCtx: *mut ::std::os::raw::c_void, cols: *mut i64, lens: *mut u64, cap: u64) -> u64;
    pub fn mul_eval_proves_hint(
        pSetupCtx: *mut ::std::os::raw::c_void,
        k: u64,
        constPols: *const u64,
        constLen: u64,
        r0: u64,
        r1: u64,
        bus: *mut u64,
        tuple: *mut u64,
        len: u64,
    ) -> u64;
    pub fn mul_reset();
    pub fn mul_clear_registry();
    pub fn mul_fold(airId: u64, hostAcc: *mut u64);
    pub fn mul_air_has_owned(airId: u64) -> u64;
    pub fn mul_set_device_export(enabled: u64);
    pub fn mul_air_device_owned(airId: u64) -> u64;
    pub fn mul_sync_commits(expectedCommits: u64) -> u64;
    pub fn mul_commit_count() -> u64;
}

// Type definitions
pub type ProofDoneCallback =
    ::std::option::Option<unsafe extern "C" fn(instanceId: u64, proofType: *const ::std::os::raw::c_char)>;
